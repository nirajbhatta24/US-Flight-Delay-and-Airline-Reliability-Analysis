
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Temporal Trends"
)


try:

    register_processed_view(spark)


    # ==========================================
    # 1. MONTHLY PERFORMANCE AGGREGATION
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW monthly_metrics AS

        SELECT

            month_start,

            YEAR(month_start) AS flight_year,

            MONTH(month_start) AS flight_month,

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

            SUM(

                CASE
                    WHEN arrival_eligible_flag = 1
                    THEN arr_delay
                END

            ) AS net_arrival_delay,

            SUM(positive_arrival_delay_minutes)
                AS total_positive_delay,

            COUNT(DISTINCT flight_date)
                AS observed_days

        FROM flights_analytical

        GROUP BY month_start

    """)

    spark.catalog.cacheTable("monthly_metrics")


    # ==========================================
    # 2. MONTHLY RELIABILITY RATES
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW monthly_reliability AS

        SELECT *,

            delayed_arrivals * 100.0
                / NULLIF(eligible_arrivals, 0)
                AS arrival_delay_rate,

            on_time_arrivals * 100.0
                / NULLIF(eligible_arrivals, 0)
                AS on_time_rate,

            cancelled_flights * 100.0
                / NULLIF(total_flights, 0)
                AS cancellation_rate,

            diverted_flights * 100.0
                / NULLIF(total_flights, 0)
                AS diversion_rate,

            extreme_delays * 100.0
                / NULLIF(eligible_arrivals, 0)
                AS extreme_delay_rate,

            net_arrival_delay * 1.0
                / NULLIF(eligible_arrivals, 0)
                AS mean_arrival_delay

        FROM monthly_metrics

    """)


    # ==========================================
    # 3. MONTHLY FLIGHT RELIABILITY
    # ==========================================

    print("\n===== MONTHLY FLIGHT RELIABILITY =====")

    spark.sql("""

        SELECT

            month_start,

            total_flights,

            eligible_arrivals,

            delayed_arrivals,

            ROUND(on_time_rate, 2)
                AS on_time_percentage,

            ROUND(arrival_delay_rate, 2)
                AS arrival_delay_percentage,

            ROUND(cancellation_rate, 2)
                AS cancellation_percentage,

            ROUND(diversion_rate, 2)
                AS diversion_percentage,

            ROUND(extreme_delay_rate, 2)
                AS extreme_delay_percentage,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay

        FROM monthly_reliability

        ORDER BY month_start

    """).show(20, truncate=False)


    # ==========================================
    # 4. MONTHLY DELAY BURDEN
    # ==========================================

    print("\n===== MONTHLY POSITIVE DELAY BURDEN =====")

    spark.sql("""

        SELECT

            month_start,

            total_positive_delay,

            ROUND(
                total_positive_delay / 60.0,
                2
            ) AS positive_delay_hours,

            ROUND(

                total_positive_delay * 1.0
                / NULLIF(eligible_arrivals, 0),

                2

            ) AS delay_minutes_per_eligible_flight,

            ROUND(

                total_positive_delay * 1.0
                / NULLIF(observed_days, 0),

                2

            ) AS average_daily_delay_minutes

        FROM monthly_metrics

        ORDER BY month_start

    """).show(20, truncate=False)


    # ==========================================
    # 5. MONTHLY PERFORMANCE RANKING
    # ==========================================

    print("\n===== MONTHLY PERFORMANCE RANKING =====")

    spark.sql("""

        SELECT

            DENSE_RANK() OVER (

                ORDER BY on_time_rate DESC

            ) AS reliability_rank,

            month_start,

            eligible_arrivals,

            ROUND(on_time_rate, 2)
                AS on_time_percentage,

            ROUND(arrival_delay_rate, 2)
                AS delay_percentage,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay

        FROM monthly_reliability

        ORDER BY reliability_rank,
                 month_start

    """).show(20, truncate=False)


    # ==========================================
    # 6. MONTH-TO-MONTH CHANGE
    # ==========================================

    print("\n===== MONTH-TO-MONTH DELAY CHANGE =====")

    spark.sql("""

        WITH monthly_changes AS (

            SELECT

                month_start,

                arrival_delay_rate,

                LAG(arrival_delay_rate) OVER (

                    ORDER BY month_start

                ) AS previous_month_rate

            FROM monthly_reliability

        )

        SELECT

            month_start,

            ROUND(arrival_delay_rate, 2)
                AS current_delay_rate,

            ROUND(previous_month_rate, 2)
                AS previous_delay_rate,

            ROUND(

                arrival_delay_rate
                - previous_month_rate,

                2

            ) AS change_percentage_points,

            CASE

                WHEN previous_month_rate IS NULL
                    THEN 'No Previous Month'

                WHEN arrival_delay_rate
                    > previous_month_rate
                    THEN 'Deteriorated'

                WHEN arrival_delay_rate
                    < previous_month_rate
                    THEN 'Improved'

                ELSE 'Unchanged'

            END AS performance_change

        FROM monthly_changes

        ORDER BY month_start

    """).show(20, truncate=False)


    # ==========================================
    # 7. THREE-MONTH ROLLING DELAY RATE
    # ==========================================

    print("\n===== THREE-MONTH ROLLING DELAY RATE =====")

    spark.sql("""

        WITH rolling_metrics AS (

            SELECT

                month_start,

                arrival_delay_rate,

                SUM(delayed_arrivals) OVER (

                    ORDER BY month_start

                    ROWS BETWEEN 2 PRECEDING
                         AND CURRENT ROW

                ) AS rolling_delayed_flights,

                SUM(eligible_arrivals) OVER (

                    ORDER BY month_start

                    ROWS BETWEEN 2 PRECEDING
                         AND CURRENT ROW

                ) AS rolling_eligible_flights,

                COUNT(*) OVER (

                    ORDER BY month_start

                    ROWS BETWEEN 2 PRECEDING
                         AND CURRENT ROW

                ) AS months_in_window

            FROM monthly_reliability

        )

        SELECT

            month_start,

            ROUND(arrival_delay_rate, 2)
                AS monthly_delay_rate,

            CASE

                WHEN months_in_window = 3

                THEN ROUND(

                    rolling_delayed_flights
                    * 100.0
                    / NULLIF(rolling_eligible_flights, 0),

                    2

                )

            END AS rolling_3_month_rate,

            months_in_window

        FROM rolling_metrics

        ORDER BY month_start

    """).show(20, truncate=False)


    # ==========================================
    # 8. YEARLY COVERAGE AND PERFORMANCE
    # ==========================================

    print("\n===== YEARLY PERFORMANCE AND COVERAGE =====")

    spark.sql("""

        SELECT

            flight_year,

            MIN(month_start) AS first_month,

            MAX(month_start) AS last_month,

            COUNT(*) AS observed_months,

            SUM(observed_days) AS observed_days,

            SUM(total_flights) AS total_flights,

            ROUND(

                SUM(delayed_arrivals) * 100.0
                / NULLIF(SUM(eligible_arrivals), 0),

                2

            ) AS arrival_delay_rate,

            ROUND(

                SUM(cancelled_flights) * 100.0
                / NULLIF(SUM(total_flights), 0),

                2

            ) AS cancellation_rate,

            ROUND(

                SUM(diverted_flights) * 100.0
                / NULLIF(SUM(total_flights), 0),

                2

            ) AS diversion_rate

        FROM monthly_metrics

        GROUP BY flight_year

        ORDER BY flight_year

    """).show(truncate=False)


    # ==========================================
    # 9. MATCHED YEAR-OVER-YEAR COMPARISON
    # JANUARY TO AUGUST ONLY
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW comparable_years AS

        SELECT

            flight_year,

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

            SUM(delayed_arrivals) * 100.0
                / NULLIF(SUM(eligible_arrivals), 0)
                AS arrival_delay_rate,

            SUM(cancelled_flights) * 100.0
                / NULLIF(SUM(total_flights), 0)
                AS cancellation_rate,

            SUM(diverted_flights) * 100.0
                / NULLIF(SUM(total_flights), 0)
                AS diversion_rate,

            SUM(net_arrival_delay) * 1.0
                / NULLIF(SUM(eligible_arrivals), 0)
                AS mean_arrival_delay

        FROM monthly_metrics

        WHERE flight_month BETWEEN 1 AND 8

        GROUP BY flight_year

    """)


    print("\n===== JANUARY-AUGUST YEAR COMPARISON =====")

    spark.sql("""

        SELECT

            flight_year,

            total_flights,

            eligible_arrivals,

            delayed_arrivals,

            cancelled_flights,

            diverted_flights,

            ROUND(arrival_delay_rate, 4)
                AS arrival_delay_rate,

            ROUND(cancellation_rate, 4)
                AS cancellation_rate,

            ROUND(diversion_rate, 4)
                AS diversion_rate,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay

        FROM comparable_years

        ORDER BY flight_year

    """).show(truncate=False)


    # ==========================================
    # 10. MATCHED YEAR-OVER-YEAR CHANGES
    # ==========================================

    print("\n===== MATCHED YEAR-OVER-YEAR CHANGES =====")

    spark.sql("""

        SELECT

            b.total_flights - a.total_flights
                AS flight_volume_change,

            ROUND(

                (b.total_flights - a.total_flights)
                * 100.0 / NULLIF(a.total_flights, 0),

                4

            ) AS flight_volume_change_pct,

            b.delayed_arrivals - a.delayed_arrivals
                AS delayed_flight_change,

            b.cancelled_flights - a.cancelled_flights
                AS cancelled_flight_change,

            b.diverted_flights - a.diverted_flights
                AS diverted_flight_change,

            ROUND(

                b.arrival_delay_rate
                - a.arrival_delay_rate,

                4

            ) AS arrival_delay_change_pp,

            ROUND(

                b.cancellation_rate
                - a.cancellation_rate,

                4

            ) AS cancellation_change_pp,

            ROUND(

                b.diversion_rate
                - a.diversion_rate,

                4

            ) AS diversion_change_pp,

            ROUND(

                b.mean_arrival_delay
                - a.mean_arrival_delay,

                4

            ) AS mean_arrival_delay_change

        FROM comparable_years a

        CROSS JOIN comparable_years b

        WHERE a.flight_year = 2025
          AND b.flight_year = 2026

    """).show(vertical=True, truncate=False)


    # ==========================================
    # 11. SAME-MONTH YEAR-OVER-YEAR COMPARISON
    # ==========================================

    print("\n===== SAME-MONTH YEAR-OVER-YEAR COMPARISON =====")

    spark.sql("""

        SELECT

            DATE_FORMAT(a.month_start, 'MMMM')
                AS month_name,

            ROUND(a.arrival_delay_rate, 2)
                AS delay_rate_2025,

            ROUND(b.arrival_delay_rate, 2)
                AS delay_rate_2026,

            ROUND(

                b.arrival_delay_rate
                - a.arrival_delay_rate,

                2

            ) AS delay_change_pp,

            ROUND(a.cancellation_rate, 2)
                AS cancellation_rate_2025,

            ROUND(b.cancellation_rate, 2)
                AS cancellation_rate_2026,

            ROUND(

                b.cancellation_rate
                - a.cancellation_rate,

                2

            ) AS cancellation_change_pp

        FROM monthly_reliability a

        INNER JOIN monthly_reliability b

            ON a.flight_month = b.flight_month

        WHERE a.flight_year = 2025
          AND b.flight_year = 2026

        ORDER BY a.flight_month

    """).show(8, truncate=False)


    # Silent internal validation

    validation = spark.sql("""

        SELECT

            COUNT(*) AS total_months,

            SUM(observed_days) AS total_days,

            SUM(total_flights) AS total_flights,

            SUM(eligible_arrivals) AS eligible_arrivals,

            SUM(delayed_arrivals) AS delayed_arrivals,

            SUM(cancelled_flights) AS cancelled_flights,

            SUM(diverted_flights) AS diverted_flights,

            SUM(total_positive_delay)
                AS total_positive_delay,

            COUNT_IF(

                observed_days <>
                DAY(LAST_DAY(month_start))

            ) AS incomplete_months

        FROM monthly_metrics

    """).first()

    assert validation["total_months"] == 20
    assert validation["total_days"] == 608
    assert validation["total_flights"] == 500000
    assert validation["eligible_arrivals"] == 489636
    assert validation["delayed_arrivals"] == 111704
    assert validation["cancelled_flights"] == 8884
    assert validation["diverted_flights"] == 1480
    assert validation["total_positive_delay"] == 8687668
    assert validation["incomplete_months"] == 0


finally:

    spark.catalog.clearCache()

    spark.stop()
