
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Airline Reliability"
)


try:

    register_processed_view(spark)


    # ==========================================
    # 1. AIRLINE RELIABILITY METRICS
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW airline_metrics AS

        SELECT

            airline_code,
            airline,

            COUNT(*) AS total_flights,

            COUNT_IF(flight_outcome = 'Completed')
                AS completed_flights,

            COUNT_IF(flight_outcome = 'Cancelled')
                AS cancelled_flights,

            COUNT_IF(flight_outcome = 'Diverted')
                AS diverted_flights,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_arrivals,

            COUNT_IF(arrival_delayed_flag = 1)
                AS delayed_arrivals,

            COUNT_IF(arrival_on_time_flag = 1)
                AS on_time_arrivals,

            COUNT_IF(extreme_arrival_delay_flag = 1)
                AS extreme_delays,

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

            AVG(delay_recovery_minutes)
                AS mean_recovery,

            COUNT(recovered_to_on_time_flag)
                AS eligible_delayed_departures,

            COUNT_IF(recovered_to_on_time_flag = 1)
                AS recovered_flights,

            SUM(positive_arrival_delay_minutes)
                AS total_positive_delay

        FROM flights_analytical

        GROUP BY airline_code, airline

    """)

    spark.catalog.cacheTable("airline_metrics")


    # ==========================================
    # 2. AIRLINE PERFORMANCE RATES
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW airline_reliability AS

        SELECT *,

            completed_flights * 100.0
                / NULLIF(total_flights, 0)
                AS completion_rate,

            cancelled_flights * 100.0
                / NULLIF(total_flights, 0)
                AS cancellation_rate,

            diverted_flights * 100.0
                / NULLIF(total_flights, 0)
                AS diversion_rate,

            (cancelled_flights + diverted_flights)
                * 100.0 / NULLIF(total_flights, 0)
                AS disruption_rate,

            on_time_arrivals * 100.0
                / NULLIF(eligible_arrivals, 0)
                AS on_time_rate,

            delayed_arrivals * 100.0
                / NULLIF(eligible_arrivals, 0)
                AS arrival_delay_rate,

            extreme_delays * 100.0
                / NULLIF(eligible_arrivals, 0)
                AS extreme_delay_rate,

            recovered_flights * 100.0
                / NULLIF(eligible_delayed_departures, 0)
                AS recovery_rate

        FROM airline_metrics

    """)


    # ==========================================
    # 3. AIRLINE FLIGHT VOLUME
    # ==========================================

    print("\n===== AIRLINE FLIGHT VOLUME =====")

    spark.sql("""

        SELECT

            airline_code,
            airline,
            total_flights,
            completed_flights,
            cancelled_flights,
            diverted_flights

        FROM airline_metrics

        ORDER BY total_flights DESC

    """).show(14, truncate=False)


    # ==========================================
    # 4. AIRLINE RELIABILITY RANKING
    # ==========================================

    print("\n===== AIRLINE ON-TIME RELIABILITY RANKING =====")

    spark.sql("""

        SELECT

            DENSE_RANK() OVER (
                ORDER BY on_time_rate DESC
            ) AS reliability_rank,

            airline_code,

            eligible_arrivals,
            on_time_arrivals,
            delayed_arrivals,

            ROUND(on_time_rate, 2)
                AS on_time_percentage,

            ROUND(arrival_delay_rate, 2)
                AS delay_percentage

        FROM airline_reliability

        ORDER BY reliability_rank, airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 5. AIRLINE DISRUPTION PERFORMANCE
    # ==========================================

    print("\n===== AIRLINE DISRUPTION PERFORMANCE =====")

    spark.sql("""

        SELECT

            airline_code,

            total_flights,

            ROUND(completion_rate, 2)
                AS completion_percentage,

            ROUND(cancellation_rate, 2)
                AS cancellation_percentage,

            ROUND(diversion_rate, 2)
                AS diversion_percentage,

            ROUND(disruption_rate, 2)
                AS disruption_percentage

        FROM airline_reliability

        ORDER BY disruption_rate DESC,
                 airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 6. AIRLINE DELAY STATISTICS
    # ==========================================

    print("\n===== AIRLINE DELAY STATISTICS =====")

    spark.sql("""

        SELECT

            airline_code,

            ROUND(mean_departure_delay, 2)
                AS mean_departure_delay,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay,

            extreme_delays,

            ROUND(extreme_delay_rate, 2)
                AS extreme_delay_percentage,

            total_positive_delay,

            ROUND(
                total_positive_delay
                / NULLIF(eligible_arrivals, 0),
                2
            ) AS positive_delay_per_flight

        FROM airline_reliability

        ORDER BY mean_arrival_delay ASC,
                 airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 7. AIRLINE OPERATIONAL RECOVERY
    # ==========================================

    print("\n===== AIRLINE OPERATIONAL RECOVERY =====")

    spark.sql("""

        SELECT

            airline_code,

            eligible_delayed_departures,
            recovered_flights,

            eligible_delayed_departures
                - recovered_flights
                AS remained_delayed,

            ROUND(mean_recovery, 2)
                AS mean_recovery_minutes,

            ROUND(recovery_rate, 2)
                AS recovery_percentage

        FROM airline_reliability

        ORDER BY recovery_rate DESC,
                 airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 8. OVERALL BENCHMARK COMPARISON
    # ==========================================

    print("\n===== AIRLINE BENCHMARK COMPARISON =====")

    spark.sql("""

        WITH overall_benchmark AS (

            SELECT

                SUM(on_time_arrivals) * 100.0
                    / NULLIF(SUM(eligible_arrivals), 0)
                    AS benchmark_rate

            FROM airline_metrics

        )

        SELECT

            a.airline_code,

            ROUND(a.on_time_rate, 2)
                AS airline_on_time_rate,

            ROUND(b.benchmark_rate, 2)
                AS overall_on_time_rate,

            ROUND(
                a.on_time_rate - b.benchmark_rate,
                2
            ) AS difference_percentage_points,

            CASE

                WHEN a.on_time_rate > b.benchmark_rate
                    THEN 'Above Benchmark'

                WHEN a.on_time_rate < b.benchmark_rate
                    THEN 'Below Benchmark'

                ELSE 'Equal to Benchmark'

            END AS performance_status

        FROM airline_reliability a

        CROSS JOIN overall_benchmark b

        ORDER BY difference_percentage_points DESC,
                 airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 9. SILENT INTERNAL VALIDATION
    # ==========================================

    summary = spark.sql("""

        SELECT

            COUNT(*) AS total_airlines,

            SUM(total_flights) AS total_records,

            SUM(eligible_arrivals) AS eligible_arrivals,

            SUM(on_time_arrivals) AS on_time_arrivals,

            SUM(delayed_arrivals) AS delayed_arrivals,

            SUM(cancelled_flights) AS cancelled_flights,

            SUM(diverted_flights) AS diverted_flights,

            SUM(extreme_delays) AS extreme_delays,

            SUM(recovered_flights) AS recovered_flights

        FROM airline_metrics

    """).first()

    assert summary["total_airlines"] == 14
    assert summary["total_records"] == 500000
    assert summary["eligible_arrivals"] == 489636
    assert summary["on_time_arrivals"] == 377932
    assert summary["delayed_arrivals"] == 111704
    assert summary["cancelled_flights"] == 8884
    assert summary["diverted_flights"] == 1480
    assert summary["extreme_delays"] == 16828
    assert summary["recovered_flights"] == 21459


finally:

    spark.catalog.clearCache()
    spark.stop()
