
from flight_common import (
    create_spark,
    register_raw_view
)


spark = create_spark(
    "US Flight Analysis - Outlier Analysis"
)


try:

    register_raw_view(spark)

    spark.catalog.cacheTable("flights_raw")


    # ==========================================
    # 1. PREPARE NUMERICAL ATTRIBUTES
    # ==========================================

    spark.sql("""
        CREATE OR REPLACE TEMP VIEW numerical_values AS

        SELECT
            attribute,
            value

        FROM flights_raw

        LATERAL VIEW STACK(

            8,

            'dep_delay', dep_delay,
            'arr_delay', arr_delay,
            'distance', distance,
            'sched_elapsed_time', sched_elapsed_time,
            'actual_elapsed_time', actual_elapsed_time,
            'air_time', air_time,
            'taxi_out', taxi_out,
            'taxi_in', taxi_in

        ) numerical AS attribute, value

        WHERE value IS NOT NULL
    """)


    # ==========================================
    # 2. QUARTILE AND IQR CALCULATION
    # ==========================================

    spark.sql("""
        CREATE OR REPLACE TEMP VIEW outlier_bounds AS

        WITH quartiles AS (

            SELECT

                attribute,

                COUNT(*) AS valid_records,

                PERCENTILE_APPROX(
                    value,
                    ARRAY(0.25, 0.50, 0.75),
                    10000
                ) AS quartile_values

            FROM numerical_values

            GROUP BY attribute
        )

        SELECT

            attribute,

            valid_records,

            quartile_values[0] AS q1,

            quartile_values[1] AS median,

            quartile_values[2] AS q3,

            quartile_values[2]
                - quartile_values[0] AS iqr,

            quartile_values[0] - 1.5 * (
                quartile_values[2] - quartile_values[0]
            ) AS lower_bound,

            quartile_values[2] + 1.5 * (
                quartile_values[2] - quartile_values[0]
            ) AS upper_bound

        FROM quartiles
    """)

    spark.catalog.cacheTable("outlier_bounds")

    print("\n===== QUARTILES AND IQR BOUNDS =====")

    spark.sql("""
        SELECT *
        FROM outlier_bounds
        ORDER BY attribute
    """).show(20, truncate=False)


    # ==========================================
    # 3. IQR OUTLIER DETECTION
    # ==========================================

    print("\n===== IQR OUTLIER SUMMARY =====")

    spark.sql("""
        WITH classified_values AS (

            SELECT

                n.attribute,

                n.value,

                CASE
                    WHEN n.value < b.lower_bound
                        THEN 'Lower Outlier'

                    WHEN n.value > b.upper_bound
                        THEN 'Upper Outlier'

                    ELSE 'Within Bounds'

                END AS outlier_status

            FROM numerical_values n

            INNER JOIN outlier_bounds b

                ON n.attribute = b.attribute
        )

        SELECT

            attribute,

            COUNT(*) AS valid_records,

            SUM(
                CASE
                    WHEN outlier_status = 'Lower Outlier'
                    THEN 1 ELSE 0
                END
            ) AS lower_outliers,

            SUM(
                CASE
                    WHEN outlier_status = 'Upper Outlier'
                    THEN 1 ELSE 0
                END
            ) AS upper_outliers,

            SUM(
                CASE
                    WHEN outlier_status <> 'Within Bounds'
                    THEN 1 ELSE 0
                END
            ) AS total_outliers,

            ROUND(

                SUM(
                    CASE
                        WHEN outlier_status <> 'Within Bounds'
                        THEN 1 ELSE 0
                    END
                ) * 100.0 / COUNT(*),

                4

            ) AS outlier_percentage

        FROM classified_values

        GROUP BY attribute

        ORDER BY outlier_percentage DESC
    """).show(20, truncate=False)


    # ==========================================
    # 4. EXTREME ARRIVAL DELAYS
    # ==========================================

    print("\n===== EXTREME ARRIVAL DELAY ANALYSIS =====")

    spark.sql("""
        SELECT

            COUNT(*) AS completed_flights,

            SUM(
                CASE WHEN arr_delay >= 120
                    THEN 1 ELSE 0 END
            ) AS delay_2_hours_or_more,

            SUM(
                CASE WHEN arr_delay >= 360
                    THEN 1 ELSE 0 END
            ) AS delay_6_hours_or_more,

            SUM(
                CASE WHEN arr_delay >= 720
                    THEN 1 ELSE 0 END
            ) AS delay_12_hours_or_more,

            SUM(
                CASE WHEN arr_delay >= 1440
                    THEN 1 ELSE 0 END
            ) AS delay_24_hours_or_more,

            MAX(arr_delay) AS maximum_delay_minutes,

            ROUND(
                MAX(arr_delay) / 60.0, 2
            ) AS maximum_delay_hours

        FROM flights_raw

        WHERE cancelled = 0
          AND diverted = 0
          AND arr_delay IS NOT NULL
    """).show(truncate=False)


    # ==========================================
    # 5. ARRIVAL DELAY PERCENTILES
    # ==========================================

    print("\n===== ARRIVAL DELAY PERCENTILES =====")

    spark.sql("""
        SELECT

            MIN(arr_delay) AS minimum,

            PERCENTILE_APPROX(
                arr_delay, 0.50, 10000
            ) AS p50,

            PERCENTILE_APPROX(
                arr_delay, 0.75, 10000
            ) AS p75,

            PERCENTILE_APPROX(
                arr_delay, 0.90, 10000
            ) AS p90,

            PERCENTILE_APPROX(
                arr_delay, 0.95, 10000
            ) AS p95,

            PERCENTILE_APPROX(
                arr_delay, 0.99, 10000
            ) AS p99,

            MAX(arr_delay) AS maximum

        FROM flights_raw

        WHERE cancelled = 0
          AND diverted = 0
          AND arr_delay IS NOT NULL
    """).show(truncate=False)


    # ==========================================
    # 6. TOP 15 EXTREME ARRIVAL DELAYS
    # ==========================================

    print("\n===== TOP 15 EXTREME ARRIVAL DELAYS =====")

    spark.sql("""
        SELECT

            flight_date,
            airline_code,
            flight_number,
            origin,
            dest,

            dep_delay,
            arr_delay,

            sched_elapsed_time,
            actual_elapsed_time,

            ROUND(
                arr_delay / 60.0, 2
            ) AS arrival_delay_hours

        FROM flights_raw

        WHERE cancelled = 0
          AND diverted = 0
          AND arr_delay IS NOT NULL

        ORDER BY arr_delay DESC,
                 flight_date,
                 airline_code,
                 flight_number

        LIMIT 15
    """).show(15, truncate=False)


    # ==========================================
    # 7. EXTREME DELAYS BY AIRLINE
    # ==========================================

    print("\n===== EXTREME DELAYS BY AIRLINE =====")

    spark.sql("""
        SELECT

            airline_code,

            COUNT(*) AS eligible_completed_flights,

            SUM(
                CASE WHEN arr_delay >= 120
                    THEN 1 ELSE 0 END
            ) AS extreme_delay_flights,

            ROUND(

                SUM(
                    CASE WHEN arr_delay >= 120
                        THEN 1 ELSE 0 END
                ) * 100.0 / COUNT(*),

                4

            ) AS extreme_delay_percentage,

            MAX(arr_delay) AS maximum_delay

        FROM flights_raw

        WHERE cancelled = 0
          AND diverted = 0
          AND arr_delay IS NOT NULL

        GROUP BY airline_code

        ORDER BY extreme_delay_percentage DESC
    """).show(20, truncate=False)


    # ==========================================
    # 8. NEGATIVE DELAY INVESTIGATION
    # ==========================================

    print("\n===== NEGATIVE DELAY INVESTIGATION =====")

    spark.sql("""
        SELECT

            SUM(
                CASE WHEN dep_delay < 0
                    THEN 1 ELSE 0 END
            ) AS early_departures,

            SUM(
                CASE WHEN arr_delay < 0
                    THEN 1 ELSE 0 END
            ) AS early_arrivals,

            MIN(dep_delay)
                AS minimum_departure_delay,

            MIN(arr_delay)
                AS minimum_arrival_delay

        FROM flights_raw
    """).show(truncate=False)


    # ==========================================
    # 9. INVALID NUMERICAL VALUES
    # ==========================================

    print("\n===== INVALID NUMERICAL VALUES =====")

    spark.sql("""
        SELECT

            attribute,

            COUNT(*) AS valid_observations,

            MIN(value) AS minimum_value,

            SUM(

                CASE

                    WHEN attribute IN (
                        'distance',
                        'sched_elapsed_time',
                        'actual_elapsed_time',
                        'air_time'
                    )
                    AND value <= 0

                        THEN 1

                    WHEN attribute IN (
                        'taxi_out',
                        'taxi_in'
                    )
                    AND value < 0

                        THEN 1

                    ELSE 0

                END

            ) AS invalid_records

        FROM numerical_values

        WHERE attribute NOT IN (
            'dep_delay',
            'arr_delay'
        )

        GROUP BY attribute

        ORDER BY invalid_records DESC,
                 attribute
    """).show(truncate=False)


    # ==========================================
    # 10. INVESTIGATE INVALID FLIGHT RECORDS
    # ==========================================

    print("\n===== INVALID FLIGHT RECORD DETAILS =====")

    spark.sql("""
        SELECT

            flight_date,
            airline_code,
            flight_number,
            origin,
            dest,
            distance,

            sched_elapsed_time,
            actual_elapsed_time,
            air_time,
            taxi_out,
            taxi_in,

            cancelled,
            diverted

        FROM flights_raw

        WHERE distance <= 0

           OR sched_elapsed_time <= 0

           OR actual_elapsed_time <= 0

           OR air_time <= 0

           OR taxi_out < 0

           OR taxi_in < 0

        ORDER BY flight_date,
                 airline_code,
                 flight_number

    """).show(50, truncate=False)


    # ==========================================
    # 11. MAXIMUM DELAY CONSISTENCY
    # ==========================================

    print("\n===== EXTREME DELAY CONSISTENCY CHECK =====")

    spark.sql("""
        SELECT

            flight_date,
            airline_code,
            flight_number,
            origin,
            dest,

            dep_delay,
            arr_delay,

            sched_elapsed_time,
            actual_elapsed_time,

            dep_delay
                + actual_elapsed_time
                - sched_elapsed_time
                AS calculated_arr_delay,

            arr_delay - (
                dep_delay
                + actual_elapsed_time
                - sched_elapsed_time
            ) AS difference_minutes

        FROM flights_raw

        WHERE cancelled = 0
          AND diverted = 0
          AND arr_delay >= 1440

        ORDER BY arr_delay DESC

        LIMIT 15

    """).show(15, truncate=False)


    # Internal validation

    assert spark.sql("""
        SELECT COUNT(*) AS total
        FROM outlier_bounds
    """).first()["total"] == 8


finally:

    spark.catalog.clearCache()

    spark.stop()
