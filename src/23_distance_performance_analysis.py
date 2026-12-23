
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Distance Performance"
)


try:

    register_processed_view(spark)

    spark.catalog.cacheTable("flights_analytical")


    # ==========================================
    # 1. DISTANCE PERFORMANCE AGGREGATION
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW distance_metrics AS

        SELECT

            distance_band,

            COUNT(*) AS total_flights,

            COUNT(DISTINCT route_id)
                AS unique_routes,

            MIN(distance)
                AS minimum_distance,

            MAX(distance)
                AS maximum_distance,

            AVG(distance)
                AS mean_distance,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_arrivals,

            COUNT_IF(arrival_delayed_flag = 1)
                AS delayed_arrivals,

            COUNT_IF(cancelled = 1)
                AS cancelled_flights,

            COUNT_IF(diverted = 1)
                AS diverted_flights,

            AVG(arrival_delayed_flag) * 100
                AS arrival_delay_rate,

            AVG(arrival_on_time_flag) * 100
                AS on_time_rate,

            AVG(cancelled) * 100
                AS cancellation_rate,

            AVG(diverted) * 100
                AS diversion_rate,

            AVG(extreme_arrival_delay_flag) * 100
                AS extreme_delay_rate,

            AVG(
                CASE
                    WHEN arrival_eligible_flag = 1
                    THEN dep_delay
                END
            ) AS mean_departure_delay,

            AVG(
                CASE
                    WHEN arrival_eligible_flag = 1
                    THEN arr_delay
                END
            ) AS mean_arrival_delay,

            AVG(sched_elapsed_time)
                AS mean_scheduled_duration,

            AVG(
                CASE
                    WHEN arrival_eligible_flag = 1
                    THEN actual_elapsed_time
                END
            ) AS mean_actual_duration,

            SUM(positive_arrival_delay_minutes)
                AS total_positive_delay,

            AVG(positive_arrival_delay_minutes)
                AS positive_delay_per_flight,

            AVG(delay_recovery_minutes)
                AS mean_recovery_minutes,

            COUNT(recovered_to_on_time_flag)
                AS eligible_delayed_departures,

            COUNT_IF(recovered_to_on_time_flag = 1)
                AS recovered_flights,

            AVG(recovered_to_on_time_flag) * 100
                AS recovery_rate

        FROM flights_analytical

        GROUP BY distance_band

    """)

    spark.catalog.cacheTable("distance_metrics")


    # ==========================================
    # 2. DISTANCE CATEGORY DISTRIBUTION
    # ==========================================

    print("\n===== DISTANCE CATEGORY DISTRIBUTION =====")

    spark.sql("""

        SELECT

            distance_band,

            total_flights,

            unique_routes,

            minimum_distance,

            maximum_distance,

            ROUND(mean_distance, 2)
                AS mean_distance,

            ROUND(

                total_flights * 100.0
                / SUM(total_flights) OVER (),

                4

            ) AS flight_percentage

        FROM distance_metrics

        ORDER BY minimum_distance

    """).show(truncate=False)


    # ==========================================
    # 3. RELIABILITY BY DISTANCE
    # ==========================================

    print("\n===== FLIGHT RELIABILITY BY DISTANCE =====")

    spark.sql("""

        SELECT

            distance_band,

            eligible_arrivals,

            delayed_arrivals,

            ROUND(on_time_rate, 2)
                AS on_time_rate,

            ROUND(arrival_delay_rate, 2)
                AS arrival_delay_rate,

            ROUND(cancellation_rate, 2)
                AS cancellation_rate,

            ROUND(diversion_rate, 2)
                AS diversion_rate,

            ROUND(extreme_delay_rate, 2)
                AS extreme_delay_rate,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay

        FROM distance_metrics

        ORDER BY minimum_distance

    """).show(truncate=False)


    # ==========================================
    # 4. DELAY BURDEN BY DISTANCE
    # ==========================================

    print("\n===== DELAY BURDEN BY DISTANCE =====")

    spark.sql("""

        WITH overall_burden AS (

            SELECT

                SUM(total_positive_delay)
                    AS overall_delay_minutes

            FROM distance_metrics

        )

        SELECT

            d.distance_band,

            d.eligible_arrivals,

            d.total_positive_delay,

            ROUND(
                d.total_positive_delay / 60.0,
                2
            ) AS total_delay_hours,

            ROUND(
                d.positive_delay_per_flight,
                2
            ) AS delay_minutes_per_flight,

            ROUND(

                d.total_positive_delay * 100.0

                / NULLIF(b.overall_delay_minutes, 0),

                4

            ) AS delay_burden_share

        FROM distance_metrics d

        CROSS JOIN overall_burden b

        ORDER BY d.minimum_distance

    """).show(truncate=False)


    # ==========================================
    # 5. OPERATIONAL RECOVERY BY DISTANCE
    # ==========================================

    print("\n===== OPERATIONAL RECOVERY BY DISTANCE =====")

    spark.sql("""

        SELECT

            distance_band,

            eligible_delayed_departures,

            recovered_flights,

            eligible_delayed_departures
                - recovered_flights
                AS remained_delayed,

            ROUND(mean_departure_delay, 2)
                AS mean_departure_delay,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay,

            ROUND(mean_recovery_minutes, 2)
                AS mean_recovery_minutes,

            ROUND(recovery_rate, 2)
                AS recovery_rate

        FROM distance_metrics

        ORDER BY minimum_distance

    """).show(truncate=False)


    # ==========================================
    # 6. DISTANCE AND DEPARTURE PERIOD
    # ==========================================

    print("\n===== DISTANCE AND DEPARTURE PERIOD INTERACTION =====")

    spark.sql("""

        SELECT

            distance_band,

            departure_period,

            COUNT(*) AS total_flights,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_arrivals,

            ROUND(
                AVG(arrival_delayed_flag) * 100,
                2
            ) AS arrival_delay_rate,

            ROUND(
                AVG(cancelled) * 100,
                2
            ) AS cancellation_rate,

            ROUND(AVG(arr_delay), 2)
                AS mean_arrival_delay,

            ROUND(
                AVG(delay_recovery_minutes),
                2
            ) AS mean_recovery_minutes,

            ROUND(
                AVG(recovered_to_on_time_flag) * 100,
                2
            ) AS recovery_rate,

            CASE

                WHEN COUNT_IF(
                    arrival_eligible_flag = 1
                ) >= 500

                THEN 'Supported'

                ELSE 'Limited Sample'

            END AS sample_status

        FROM flights_analytical

        GROUP BY distance_band, departure_period

        ORDER BY

            MIN(distance),

            CASE departure_period

                WHEN 'Overnight' THEN 1
                WHEN 'Morning' THEN 2
                WHEN 'Afternoon' THEN 3
                WHEN 'Evening' THEN 4

                ELSE 5

            END

    """).show(16, truncate=False)


    # ==========================================
    # 7. DISTANCE AND FLIGHT DURATION
    # ==========================================

    print("\n===== DISTANCE AND FLIGHT DURATION =====")

    spark.sql("""

        SELECT

            distance_band,

            COUNT(*) AS eligible_flights,

            ROUND(AVG(distance), 2)
                AS mean_distance,

            ROUND(AVG(sched_elapsed_time), 2)
                AS mean_scheduled_duration,

            ROUND(AVG(actual_elapsed_time), 2)
                AS mean_actual_duration,

            ROUND(

                AVG(
                    sched_elapsed_time
                    - actual_elapsed_time
                ),

                2

            ) AS mean_duration_difference

        FROM flights_analytical

        WHERE arrival_eligible_flag = 1

          AND sched_elapsed_time > 0

          AND actual_elapsed_time > 0

        GROUP BY distance_band

        ORDER BY MIN(distance)

    """).show(truncate=False)


    # ==========================================
    # 8. FLIGHT-LEVEL CORRELATION ANALYSIS
    # ==========================================

    print("\n===== DISTANCE CORRELATION ANALYSIS =====")

    spark.sql("""

        SELECT

            COUNT(*) AS eligible_flights,

            ROUND(

                CORR(
                    CAST(distance AS DOUBLE),
                    CAST(arr_delay AS DOUBLE)
                ),

                4

            ) AS distance_arrival_delay_correlation,

            ROUND(

                CORR(
                    CAST(distance AS DOUBLE),
                    CAST(dep_delay AS DOUBLE)
                ),

                4

            ) AS distance_departure_delay_correlation,

            ROUND(

                CORR(
                    CAST(distance AS DOUBLE),
                    CAST(delay_recovery_minutes AS DOUBLE)
                ),

                4

            ) AS distance_recovery_correlation,

            ROUND(

                CORR(
                    CAST(distance AS DOUBLE),
                    CAST(sched_elapsed_time AS DOUBLE)
                ),

                4

            ) AS distance_duration_correlation

        FROM flights_analytical

        WHERE arrival_eligible_flag = 1

    """).show(vertical=True, truncate=False)


    # Silent internal validation

    validation = spark.sql("""

        SELECT

            COUNT(*) AS distance_categories,

            SUM(total_flights)
                AS total_flights,

            SUM(eligible_arrivals)
                AS eligible_arrivals,

            SUM(delayed_arrivals)
                AS delayed_arrivals,

            SUM(cancelled_flights)
                AS cancelled_flights,

            SUM(diverted_flights)
                AS diverted_flights,

            SUM(total_positive_delay)
                AS total_positive_delay,

            SUM(recovered_flights)
                AS recovered_flights

        FROM distance_metrics

    """).first()

    assert validation["distance_categories"] == 4
    assert validation["total_flights"] == 500000
    assert validation["eligible_arrivals"] == 489636
    assert validation["delayed_arrivals"] == 111704
    assert validation["cancelled_flights"] == 8884
    assert validation["diverted_flights"] == 1480
    assert validation["total_positive_delay"] == 8687668
    assert validation["recovered_flights"] == 21459


finally:

    spark.catalog.clearCache()

    spark.stop()
