
from flight_common import create_spark

from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Overall Reliability"
)


try:

    register_processed_view(spark)

    spark.catalog.cacheTable("flights_analytical")


    # ==========================================
    # 1. OVERALL RELIABILITY METRICS
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW reliability_metrics AS

        SELECT

            COUNT(*) AS total_flights,

            COUNT_IF(flight_outcome = 'Completed')
                AS completed_flights,

            COUNT_IF(flight_outcome = 'Cancelled')
                AS cancelled_flights,

            COUNT_IF(flight_outcome = 'Diverted')
                AS diverted_flights,

            COUNT_IF(
                flight_outcome IN ('Cancelled', 'Diverted')
            ) AS disrupted_flights,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_arrivals,

            COUNT_IF(arrival_delayed_flag = 1)
                AS delayed_arrivals,

            COUNT_IF(arrival_on_time_flag = 1)
                AS on_time_arrivals,

            COUNT_IF(extreme_arrival_delay_flag = 1)
                AS extreme_delays,

            COUNT(recovered_to_on_time_flag)
                AS eligible_delayed_departures,

            COUNT_IF(recovered_to_on_time_flag = 1)
                AS recovered_flights

        FROM flights_analytical

    """)


    # ==========================================
    # 2. OVERALL FLIGHT RELIABILITY RATES
    # ==========================================

    print("\n===== OVERALL FLIGHT RELIABILITY =====")

    spark.sql("""

        WITH reliability_indicators AS (

            SELECT STACK(

                8,

                'Completion Rate',
                completed_flights,
                total_flights,

                'Cancellation Rate',
                cancelled_flights,
                total_flights,

                'Diversion Rate',
                diverted_flights,
                total_flights,

                'Disruption Rate',
                disrupted_flights,
                total_flights,

                'On-Time Arrival Rate',
                on_time_arrivals,
                eligible_arrivals,

                'Arrival Delay Rate',
                delayed_arrivals,
                eligible_arrivals,

                'Extreme Arrival Delay Rate',
                extreme_delays,
                eligible_arrivals,

                'Recovery to On-Time Rate',
                recovered_flights,
                eligible_delayed_departures

            ) AS (

                reliability_indicator,
                flight_count,
                reference_total

            )

            FROM reliability_metrics

        )

        SELECT

            reliability_indicator,
            flight_count,
            reference_total,

            ROUND(

                flight_count * 100.0
                / NULLIF(reference_total, 0),

                4

            ) AS percentage

        FROM reliability_indicators

    """).show(8, truncate=False)


    # ==========================================
    # 3. DEPARTURE AND ARRIVAL STATISTICS
    # ==========================================

    print("\n===== OVERALL DELAY STATISTICS =====")

    spark.sql("""

        WITH delay_values AS (

            SELECT
                delay_type,
                delay_minutes

            FROM flights_analytical

            LATERAL VIEW STACK(

                2,

                'Departure Delay', dep_delay,

                'Arrival Delay', arr_delay

            ) delays AS delay_type, delay_minutes

            WHERE arrival_eligible_flag = 1
              AND delay_minutes IS NOT NULL

        )

        SELECT

            delay_type,

            COUNT(*) AS observations,

            ROUND(AVG(delay_minutes), 2)
                AS mean_delay,

            PERCENTILE_APPROX(
                delay_minutes, 0.50, 10000
            ) AS median_delay,

            PERCENTILE_APPROX(
                delay_minutes, 0.90, 10000
            ) AS p90_delay,

            MIN(delay_minutes)
                AS minimum_delay,

            MAX(delay_minutes)
                AS maximum_delay,

            ROUND(STDDEV_SAMP(delay_minutes), 2)
                AS standard_deviation

        FROM delay_values

        GROUP BY delay_type

        ORDER BY delay_type DESC

    """).show(truncate=False)


    # ==========================================
    # 4. DELAYED ARRIVAL STATISTICS
    # ==========================================

    print("\n===== SIGNIFICANTLY DELAYED ARRIVALS =====")

    spark.sql("""

        SELECT

            COUNT(*) AS delayed_flights,

            ROUND(AVG(arr_delay), 2)
                AS mean_delay,

            PERCENTILE_APPROX(
                arr_delay, 0.50, 10000
            ) AS median_delay,

            PERCENTILE_APPROX(
                arr_delay, 0.90, 10000
            ) AS p90_delay,

            MAX(arr_delay)
                AS maximum_delay,

            SUM(arr_delay)
                AS total_delay_minutes

        FROM flights_analytical

        WHERE arrival_delayed_flag = 1

    """).show(truncate=False)


    # ==========================================
    # 5. OVERALL POSITIVE DELAY BURDEN
    # ==========================================

    print("\n===== OVERALL POSITIVE DELAY BURDEN =====")

    spark.sql("""

        SELECT

            COUNT_IF(arr_delay > 0)
                AS flights_arriving_late,

            SUM(positive_arrival_delay_minutes)
                AS total_positive_delay_minutes,

            ROUND(

                SUM(positive_arrival_delay_minutes)
                / 60.0,

                2

            ) AS total_positive_delay_hours,

            ROUND(

                AVG(positive_arrival_delay_minutes),

                2

            ) AS positive_delay_per_eligible_flight,

            ROUND(

                AVG(
                    CASE
                        WHEN arr_delay > 0
                        THEN arr_delay
                    END
                ),

                2

            ) AS mean_delay_among_late_arrivals

        FROM flights_analytical

        WHERE arrival_eligible_flag = 1

    """).show(vertical=True, truncate=False)


    # ==========================================
    # 6. OVERALL OPERATIONAL RECOVERY
    # ==========================================

    print("\n===== OVERALL OPERATIONAL RECOVERY =====")

    spark.sql("""

        SELECT

            COUNT(delay_recovery_minutes)
                AS eligible_flights,

            COUNT_IF(delay_recovery_minutes > 0)
                AS flights_recovering_time,

            COUNT_IF(delay_recovery_minutes = 0)
                AS flights_with_unchanged_delay,

            COUNT_IF(delay_recovery_minutes < 0)
                AS flights_accumulating_delay,

            ROUND(AVG(delay_recovery_minutes), 2)
                AS mean_recovery_minutes,

            PERCENTILE_APPROX(
                delay_recovery_minutes, 0.50, 10000
            ) AS median_recovery_minutes

        FROM flights_analytical

    """).show(vertical=True, truncate=False)


    # Silent internal validation

    metrics = spark.table(
        "reliability_metrics"
    ).first()

    assert metrics["total_flights"] == 500000

    assert (

        metrics["completed_flights"]
        + metrics["cancelled_flights"]
        + metrics["diverted_flights"]
        == metrics["total_flights"]

    )

    assert (

        metrics["on_time_arrivals"]
        + metrics["delayed_arrivals"]
        == metrics["eligible_arrivals"]

    )

    assert (

        metrics["extreme_delays"]
        <= metrics["delayed_arrivals"]

    )


finally:

    spark.catalog.clearCache()

    spark.stop()
