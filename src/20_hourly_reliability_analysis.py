
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Hourly Reliability"
)


try:

    register_processed_view(spark)

    spark.catalog.cacheTable("flights_analytical")


    # ==========================================
    # 1. HOURLY DEPARTURE PERFORMANCE
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW hourly_departure AS

        SELECT

            sched_dep_hour AS departure_hour,

            COUNT(*) AS total_flights,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_arrivals,

            COUNT_IF(arrival_delayed_flag = 1)
                AS delayed_arrivals,

            COUNT_IF(cancelled = 1)
                AS cancelled_flights,

            AVG(dep_delay)
                AS mean_departure_delay,

            AVG(arr_delay)
                AS mean_arrival_delay,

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

            AVG(positive_arrival_delay_minutes)
                AS positive_delay_per_flight,

            SUM(positive_arrival_delay_minutes)
                AS total_positive_delay,

            AVG(delay_recovery_minutes)
                AS mean_recovery_minutes,

            AVG(recovered_to_on_time_flag) * 100
                AS recovery_rate

        FROM flights_analytical

        GROUP BY sched_dep_hour

    """)

    spark.catalog.cacheTable("hourly_departure")


    print("\n===== HOURLY DEPARTURE RELIABILITY =====")

    spark.sql("""

        SELECT

            departure_hour,

            total_flights,

            eligible_arrivals,

            ROUND(mean_departure_delay, 2)
                AS mean_departure_delay,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay,

            ROUND(arrival_delay_rate, 2)
                AS arrival_delay_rate,

            ROUND(on_time_rate, 2)
                AS on_time_rate,

            ROUND(cancellation_rate, 2)
                AS cancellation_rate,

            ROUND(diversion_rate, 2)
                AS diversion_rate,

            ROUND(extreme_delay_rate, 2)
                AS extreme_delay_rate

        FROM hourly_departure

        ORDER BY departure_hour

    """).show(24, truncate=False)


    # ==========================================
    # 2. HOURLY ARRIVAL RELIABILITY
    # ==========================================

    print("\n===== SCHEDULED HOURLY ARRIVAL RELIABILITY =====")

    spark.sql("""

        SELECT

            sched_arr_hour AS arrival_hour,

            COUNT(*) AS total_flights,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_arrivals,

            COUNT_IF(arrival_delayed_flag = 1)
                AS delayed_arrivals,

            ROUND(AVG(arr_delay), 2)
                AS mean_arrival_delay,

            ROUND(
                AVG(arrival_delayed_flag) * 100,
                2
            ) AS arrival_delay_rate,

            ROUND(
                AVG(arrival_on_time_flag) * 100,
                2
            ) AS on_time_rate,

            ROUND(
                AVG(extreme_arrival_delay_flag) * 100,
                2
            ) AS extreme_delay_rate,

            ROUND(
                AVG(positive_arrival_delay_minutes),
                2
            ) AS positive_delay_per_flight

        FROM flights_analytical

        GROUP BY sched_arr_hour

        ORDER BY arrival_hour

    """).show(24, truncate=False)


    # ==========================================
    # 3. HOURLY DELAY BURDEN AND RECOVERY
    # ==========================================

    print("\n===== HOURLY DELAY BURDEN AND RECOVERY =====")

    spark.sql("""

        SELECT

            departure_hour,

            eligible_arrivals,

            total_positive_delay,

            ROUND(
                total_positive_delay / 60.0,
                2
            ) AS total_delay_hours,

            ROUND(positive_delay_per_flight, 2)
                AS delay_minutes_per_flight,

            ROUND(mean_recovery_minutes, 2)
                AS mean_recovery_minutes,

            ROUND(recovery_rate, 2)
                AS recovery_rate

        FROM hourly_departure

        ORDER BY departure_hour

    """).show(24, truncate=False)


    # ==========================================
    # 4. HOURLY BENCHMARK AND SAMPLE SUPPORT
    # ==========================================

    print("\n===== HOURLY BENCHMARK COMPARISON =====")

    spark.sql("""

        WITH overall_benchmark AS (

            SELECT

                SUM(delayed_arrivals) * 100.0
                / NULLIF(SUM(eligible_arrivals), 0)
                    AS benchmark_delay_rate

            FROM hourly_departure

        )

        SELECT

            h.departure_hour,

            h.eligible_arrivals,

            ROUND(h.arrival_delay_rate, 2)
                AS hourly_delay_rate,

            ROUND(b.benchmark_delay_rate, 2)
                AS benchmark_delay_rate,

            ROUND(

                h.arrival_delay_rate
                - b.benchmark_delay_rate,

                2

            ) AS difference_pp,

            CASE

                WHEN h.eligible_arrivals < 500
                    THEN 'Limited Sample'

                WHEN h.arrival_delay_rate
                     > b.benchmark_delay_rate
                    THEN 'Above Benchmark'

                ELSE 'At or Below Benchmark'

            END AS performance_status

        FROM hourly_departure h

        CROSS JOIN overall_benchmark b

        ORDER BY h.departure_hour

    """).show(24, truncate=False)


    # ==========================================
    # 5. RELIABILITY RANKING WITH MINIMUM SUPPORT
    # ==========================================

    print("\n===== SUPPORTED HOURLY RELIABILITY RANKING =====")

    spark.sql("""

        SELECT

            DENSE_RANK() OVER (

                ORDER BY arrival_delay_rate ASC

            ) AS reliability_rank,

            departure_hour,

            total_flights,

            eligible_arrivals,

            ROUND(arrival_delay_rate, 2)
                AS arrival_delay_rate,

            ROUND(on_time_rate, 2)
                AS on_time_rate,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay,

            ROUND(extreme_delay_rate, 2)
                AS extreme_delay_rate

        FROM hourly_departure

        WHERE eligible_arrivals >= 500

        ORDER BY reliability_rank,
                 departure_hour

    """).show(24, truncate=False)


    # ==========================================
    # 6. WEEKDAY AND HOURLY INTERACTION
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW weekday_hour_metrics AS

        SELECT

            day_of_week,

            weekday_name,

            sched_dep_hour AS departure_hour,

            COUNT(*) AS total_flights,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_arrivals,

            AVG(arrival_delayed_flag) * 100
                AS arrival_delay_rate,

            AVG(cancelled) * 100
                AS cancellation_rate,

            AVG(arr_delay)
                AS mean_arrival_delay

        FROM flights_analytical

        GROUP BY

            day_of_week,
            weekday_name,
            sched_dep_hour

    """)


    print("\n===== TOP 15 HIGH-DELAY WEEKDAY-HOUR COMBINATIONS =====")

    spark.sql("""

        SELECT

            weekday_name,

            departure_hour,

            eligible_arrivals,

            ROUND(arrival_delay_rate, 2)
                AS arrival_delay_rate,

            ROUND(cancellation_rate, 2)
                AS cancellation_rate,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay

        FROM weekday_hour_metrics

        WHERE eligible_arrivals >= 500

        ORDER BY arrival_delay_rate DESC,
                 day_of_week,
                 departure_hour

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 7. HIGHEST-DELAY HOUR FOR EACH WEEKDAY
    # ==========================================

    print("\n===== HIGHEST-DELAY HOUR BY WEEKDAY =====")

    spark.sql("""

        WITH ranked_hours AS (

            SELECT *,

                ROW_NUMBER() OVER (

                    PARTITION BY day_of_week

                    ORDER BY arrival_delay_rate DESC,
                             departure_hour

                ) AS risk_rank

            FROM weekday_hour_metrics

            WHERE eligible_arrivals >= 500

        )

        SELECT

            weekday_name,

            departure_hour,

            eligible_arrivals,

            ROUND(arrival_delay_rate, 2)
                AS arrival_delay_rate,

            ROUND(cancellation_rate, 2)
                AS cancellation_rate,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay

        FROM ranked_hours

        WHERE risk_rank = 1

        ORDER BY day_of_week

    """).show(7, truncate=False)


    # ==========================================
    # 8. HOURLY FLIGHT VOLUME CORRELATION
    # ==========================================

    print("\n===== HOURLY VOLUME AND DELAY CORRELATION =====")

    spark.sql("""

        SELECT

            COUNT(*) AS supported_hours,

            ROUND(

                CORR(
                    CAST(total_flights AS DOUBLE),
                    CAST(arrival_delay_rate AS DOUBLE)
                ),

                4

            ) AS volume_delay_rate_correlation,

            ROUND(

                CORR(
                    CAST(total_flights AS DOUBLE),
                    CAST(mean_arrival_delay AS DOUBLE)
                ),

                4

            ) AS volume_mean_delay_correlation

        FROM hourly_departure

        WHERE eligible_arrivals >= 500

    """).show(vertical=True, truncate=False)


    # Silent internal validation

    validation = spark.sql("""

        SELECT

            COUNT(*) AS observed_hours,

            SUM(total_flights) AS total_flights,

            SUM(eligible_arrivals) AS eligible_arrivals,

            SUM(delayed_arrivals) AS delayed_arrivals,

            SUM(cancelled_flights) AS cancelled_flights,

            SUM(total_positive_delay)
                AS total_positive_delay

        FROM hourly_departure

    """).first()

    assert validation["observed_hours"] == 24
    assert validation["total_flights"] == 500000
    assert validation["eligible_arrivals"] == 489636
    assert validation["delayed_arrivals"] == 111704
    assert validation["cancelled_flights"] == 8884
    assert validation["total_positive_delay"] == 8687668


finally:

    spark.catalog.clearCache()

    spark.stop()
