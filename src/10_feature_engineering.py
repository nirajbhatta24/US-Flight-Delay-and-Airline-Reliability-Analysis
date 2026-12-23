
from flight_common import create_spark

from flight_features import register_analytical_view


spark = create_spark(
    "US Flight Analysis - Spark SQL Feature Engineering"
)


try:

    df = register_analytical_view(spark)

    spark.catalog.cacheTable("flights_analytical")


    # ==========================================
    # 1. ANALYTICAL DATASET DIMENSIONS
    # ==========================================

    print("\n===== ANALYTICAL DATASET DIMENSIONS =====")

    total_records = spark.sql("""

        SELECT COUNT(*) AS total_records

        FROM flights_analytical

    """).first()["total_records"]

    print("Total Records:", total_records)
    print("Original Attributes: 40")
    print("Cleaned Attributes: 46")
    print("Engineered Attributes: 24")
    print("Analytical Dataset Attributes:", len(df.columns))


    # ==========================================
    # 2. SEASONAL DISTRIBUTION
    # ==========================================

    print("\n===== SEASONAL FLIGHT DISTRIBUTION =====")

    spark.sql("""

        SELECT
            season,
            COUNT(*) AS total_flights

        FROM flights_analytical

        GROUP BY season

        ORDER BY total_flights DESC

    """).show(truncate=False)


    # ==========================================
    # 3. WEEKDAY AND WEEKEND DISTRIBUTION
    # ==========================================

    print("\n===== WEEKDAY AND WEEKEND DISTRIBUTION =====")

    spark.sql("""

        SELECT

            CASE
                WHEN is_weekend = 1
                    THEN 'Weekend'
                ELSE 'Weekday'
            END AS day_type,

            COUNT(*) AS total_flights

        FROM flights_analytical

        GROUP BY is_weekend

        ORDER BY total_flights DESC

    """).show(truncate=False)


    # ==========================================
    # 4. DEPARTURE PERIOD DISTRIBUTION
    # ==========================================

    print("\n===== DEPARTURE PERIOD DISTRIBUTION =====")

    spark.sql("""

        SELECT

            departure_period,

            COUNT(*) AS total_flights,

            ROUND(AVG(dep_delay), 2)
                AS mean_departure_delay

        FROM flights_analytical

        GROUP BY departure_period

        ORDER BY total_flights DESC

    """).show(truncate=False)


    # ==========================================
    # 5. HOURLY DEPARTURE DISTRIBUTION
    # ==========================================

    print("\n===== HOURLY DEPARTURE DISTRIBUTION =====")

    spark.sql("""

        SELECT

            sched_dep_hour,

            COUNT(*) AS total_flights

        FROM flights_analytical

        GROUP BY sched_dep_hour

        ORDER BY sched_dep_hour

    """).show(24, truncate=False)


    # ==========================================
    # 6. DISTANCE BAND DISTRIBUTION
    # ==========================================

    print("\n===== DISTANCE BAND DISTRIBUTION =====")

    spark.sql("""

        SELECT

            distance_band,

            COUNT(*) AS total_flights,

            MIN(distance) AS minimum_distance,

            MAX(distance) AS maximum_distance,

            ROUND(AVG(distance), 2)
                AS mean_distance

        FROM flights_analytical

        GROUP BY distance_band

        ORDER BY minimum_distance

    """).show(truncate=False)


    # ==========================================
    # 7. FLIGHT OUTCOME DISTRIBUTION
    # ==========================================

    print("\n===== FLIGHT OUTCOME DISTRIBUTION =====")

    spark.sql("""

        SELECT

            flight_outcome,

            COUNT(*) AS total_flights

        FROM flights_analytical

        GROUP BY flight_outcome

        ORDER BY total_flights DESC

    """).show(truncate=False)


    # ==========================================
    # 8. ARRIVAL SEVERITY DISTRIBUTION
    # ==========================================

    print("\n===== ARRIVAL SEVERITY DISTRIBUTION =====")

    spark.sql("""

        SELECT

            arrival_severity,

            COUNT(*) AS total_flights,

            ROUND(AVG(arr_delay), 2)
                AS mean_arrival_delay

        FROM flights_analytical

        GROUP BY arrival_severity

        ORDER BY total_flights DESC

    """).show(truncate=False)


    # ==========================================
    # 9. DELAY RECOVERY STATISTICS
    # ==========================================

    print("\n===== DELAY RECOVERY STATISTICS =====")

    spark.sql("""

        SELECT

            COUNT(delay_recovery_minutes)
                AS eligible_flights,

            ROUND(
                AVG(delay_recovery_minutes), 4
            ) AS mean_recovery_minutes,

            MIN(delay_recovery_minutes)
                AS minimum_recovery,

            PERCENTILE_APPROX(
                delay_recovery_minutes,
                0.50,
                10000
            ) AS median_recovery,

            MAX(delay_recovery_minutes)
                AS maximum_recovery,

            ROUND(
                STDDEV_SAMP(delay_recovery_minutes),
                2
            ) AS standard_deviation

        FROM flights_analytical

    """).show(truncate=False)


    # ==========================================
    # 10. RECOVERY TO ON-TIME ARRIVAL
    # ==========================================

    print("\n===== RECOVERY TO ON-TIME ARRIVAL =====")

    spark.sql("""

        SELECT

            COUNT(recovered_to_on_time_flag)
                AS eligible_delayed_departures,

            SUM(recovered_to_on_time_flag)
                AS recovered_flights,

            COUNT_IF(recovered_to_on_time_flag = 0)
                AS remained_delayed,

            ROUND(

                SUM(recovered_to_on_time_flag)
                * 100.0 /
                NULLIF(COUNT(recovered_to_on_time_flag), 0),

                4

            ) AS recovery_percentage

        FROM flights_analytical

    """).show(truncate=False)


    # ==========================================
    # 11. POSITIVE ARRIVAL DELAY BURDEN
    # ==========================================

    print("\n===== POSITIVE ARRIVAL DELAY BURDEN =====")

    spark.sql("""

        SELECT

            COUNT(positive_arrival_delay_minutes)
                AS eligible_flights,

            SUM(positive_arrival_delay_minutes)
                AS total_delay_minutes,

            ROUND(
                SUM(positive_arrival_delay_minutes)
                / 60.0,
                2
            ) AS total_delay_hours,

            ROUND(
                AVG(positive_arrival_delay_minutes),
                2
            ) AS mean_positive_delay,

            MAX(positive_arrival_delay_minutes)
                AS maximum_positive_delay

        FROM flights_analytical

    """).show(truncate=False)


    # ==========================================
    # 12. ENGINEERED FEATURE SAMPLE
    # ==========================================

    print("\n===== ENGINEERED FEATURE SAMPLE =====")

    spark.sql("""

        SELECT

            flight_date,
            weekday_name,
            season,
            sched_dep_hour,
            departure_period,
            route_id,
            distance_band,
            flight_outcome,
            arrival_severity,
            delay_recovery_minutes

        FROM flights_analytical

        ORDER BY flight_date,
                 airline_code,
                 flight_number,
                 origin,
                 dest,
                 sched_dep_time

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 13. CYCLICAL FEATURE VALIDATION
    # ==========================================

    print("\n===== CYCLICAL FEATURE VALIDATION =====")

    cyclic_validation = spark.sql("""

        SELECT

            MIN(dep_time_sin) AS dep_sin_min,

            MAX(dep_time_sin) AS dep_sin_max,

            MIN(dep_time_cos) AS dep_cos_min,

            MAX(dep_time_cos) AS dep_cos_max,

            MAX(ABS(

                POW(dep_time_sin, 2)
                + POW(dep_time_cos, 2)
                - 1

            )) AS departure_cycle_error,

            MAX(ABS(

                POW(month_sin, 2)
                + POW(month_cos, 2)
                - 1

            )) AS month_cycle_error

        FROM flights_analytical

    """)

    cyclic_validation.show(truncate=False)


    # ==========================================
    # 14. TEMPORAL FEATURE COMPLETENESS
    # ==========================================

    print("\n===== TEMPORAL FEATURE COMPLETENESS =====")

    temporal_columns = [

        "month_start",
        "quarter",
        "season",
        "weekday_name",
        "is_weekend",
        "sched_dep_minute_of_day",
        "sched_arr_minute_of_day",
        "sched_dep_hour",
        "sched_arr_hour",
        "departure_period",
        "dep_time_sin",
        "dep_time_cos",
        "month_sin",
        "month_cos"

    ]

    missing_queries = [

        f"""
        SELECT

            '{column}' AS attribute,

            COUNT_IF(`{column}` IS NULL)
                AS missing_records

        FROM flights_analytical
        """

        for column in temporal_columns

    ]

    temporal_completeness = spark.sql(
        " UNION ALL ".join(missing_queries)
    )

    temporal_completeness.show(
        14, truncate=False
    )


    # ==========================================
    # SILENT INTERNAL VALIDATION
    # ==========================================

    assert total_records == 500000

    assert len(df.columns) == 70

    assert len(
        spark.table("flights_temporal").columns
    ) == 60

    assert df.columns[:40] == spark.table(
        "flights_raw"
    ).columns

    assert temporal_completeness.filter(
        "missing_records > 0"
    ).count() == 0

    cycle = cyclic_validation.first()

    assert cycle["departure_cycle_error"] < 1e-10

    assert cycle["month_cycle_error"] < 1e-10

    invalid_features = spark.sql("""

        SELECT COUNT(*) AS invalid_records

        FROM flights_analytical

        WHERE sched_dep_minute_of_day
                  NOT BETWEEN 0 AND 1439

           OR sched_arr_minute_of_day
                  NOT BETWEEN 0 AND 1439

           OR sched_dep_hour NOT BETWEEN 0 AND 23

           OR sched_arr_hour NOT BETWEEN 0 AND 23

           OR quarter NOT BETWEEN 1 AND 4

           OR is_weekend NOT IN (0, 1)

           OR (
                arrival_eligible_flag = 1

                AND NOT (

                    (arrival_delayed_flag
                     + arrival_on_time_flag) <=> 1

                )
           )

    """).first()["invalid_records"]

    assert invalid_features == 0


finally:

    spark.catalog.clearCache()

    spark.stop()
