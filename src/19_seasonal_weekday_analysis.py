
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Seasonal and Weekday Analysis"
)


try:

    register_processed_view(spark)

    spark.catalog.cacheTable("flights_analytical")


    # ==========================================
    # 1. SEASONAL FLIGHT RELIABILITY
    # ==========================================

    print("\n===== SEASONAL FLIGHT RELIABILITY =====")

    spark.sql("""

        SELECT

            season,

            COUNT(DISTINCT month_start)
                AS observed_months,

            COUNT(DISTINCT flight_date)
                AS observed_days,

            COUNT(*) AS total_flights,

            ROUND(

                COUNT(*) * 1.0
                / COUNT(DISTINCT flight_date),

                2

            ) AS average_daily_flights,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_arrivals,

            ROUND(
                AVG(arrival_on_time_flag) * 100,
                2
            ) AS on_time_rate,

            ROUND(
                AVG(arrival_delayed_flag) * 100,
                2
            ) AS arrival_delay_rate,

            ROUND(
                AVG(cancelled) * 100,
                2
            ) AS cancellation_rate,

            ROUND(
                AVG(diverted) * 100,
                2
            ) AS diversion_rate,

            ROUND(
                AVG(extreme_arrival_delay_flag) * 100,
                2
            ) AS extreme_delay_rate,

            ROUND(AVG(arr_delay), 2)
                AS mean_arrival_delay

        FROM flights_analytical

        GROUP BY season

        ORDER BY arrival_delay_rate DESC

    """).show(truncate=False)


    # ==========================================
    # 2. SEASONAL DELAY BURDEN
    # ==========================================

    print("\n===== SEASONAL DELAY BURDEN =====")

    spark.sql("""

        SELECT

            season,

            COUNT(positive_arrival_delay_minutes)
                AS eligible_arrivals,

            SUM(positive_arrival_delay_minutes)
                AS total_positive_delay,

            ROUND(
                AVG(positive_arrival_delay_minutes),
                2
            ) AS delay_minutes_per_flight,

            ROUND(

                SUM(positive_arrival_delay_minutes)
                * 1.0 / COUNT(DISTINCT flight_date),

                2

            ) AS average_daily_delay_minutes,

            ROUND(
                AVG(delay_recovery_minutes),
                2
            ) AS mean_recovery_minutes,

            ROUND(
                AVG(recovered_to_on_time_flag) * 100,
                2
            ) AS recovery_rate

        FROM flights_analytical

        GROUP BY season

        ORDER BY delay_minutes_per_flight DESC

    """).show(truncate=False)


    # ==========================================
    # 3. MATCHED SEASONAL COMPARISON
    # JANUARY TO AUGUST IN BOTH YEARS
    # ==========================================

    print("\n===== MATCHED SEASONAL COMPARISON =====")

    spark.sql("""

        WITH seasonal_metrics AS (

            SELECT

                year AS flight_year,

                season,

                COUNT(DISTINCT month_start)
                    AS observed_months,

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

            WHERE month BETWEEN 1 AND 8

            GROUP BY year, season

        )

        SELECT

            a.season,

            a.observed_months AS months_2025,

            b.observed_months AS months_2026,

            a.total_flights AS flights_2025,

            b.total_flights AS flights_2026,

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

        FROM seasonal_metrics a

        INNER JOIN seasonal_metrics b

            ON a.season = b.season

        WHERE a.flight_year = 2025
          AND b.flight_year = 2026

        ORDER BY

            CASE a.season

                WHEN 'Winter' THEN 1
                WHEN 'Spring' THEN 2
                WHEN 'Summer' THEN 3

                ELSE 4

            END

    """).show(truncate=False)


    # ==========================================
    # 4. DAY-OF-WEEK RELIABILITY
    # ==========================================

    print("\n===== DAY-OF-WEEK RELIABILITY =====")

    spark.sql("""

        SELECT

            day_of_week,

            weekday_name,

            COUNT(DISTINCT flight_date)
                AS observed_days,

            COUNT(*) AS total_flights,

            ROUND(

                COUNT(*) * 1.0
                / COUNT(DISTINCT flight_date),

                2

            ) AS average_daily_flights,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_arrivals,

            ROUND(
                AVG(arrival_delayed_flag) * 100,
                2
            ) AS arrival_delay_rate,

            ROUND(
                AVG(arrival_on_time_flag) * 100,
                2
            ) AS on_time_rate,

            ROUND(
                AVG(cancelled) * 100,
                2
            ) AS cancellation_rate,

            ROUND(
                AVG(diverted) * 100,
                2
            ) AS diversion_rate,

            ROUND(
                AVG(extreme_arrival_delay_flag) * 100,
                2
            ) AS extreme_delay_rate,

            ROUND(AVG(arr_delay), 2)
                AS mean_arrival_delay

        FROM flights_analytical

        GROUP BY day_of_week, weekday_name

        ORDER BY day_of_week

    """).show(7, truncate=False)


    # ==========================================
    # 5. WEEKDAY VS WEEKEND PERFORMANCE
    # ==========================================

    print("\n===== WEEKDAY VS WEEKEND PERFORMANCE =====")

    spark.sql("""

        SELECT

            CASE

                WHEN is_weekend = 1
                    THEN 'Weekend'

                ELSE 'Weekday'

            END AS day_type,

            COUNT(DISTINCT flight_date)
                AS observed_days,

            COUNT(*) AS total_flights,

            ROUND(

                COUNT(*) * 1.0
                / COUNT(DISTINCT flight_date),

                2

            ) AS average_daily_flights,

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

            ROUND(
                AVG(diverted) * 100,
                2
            ) AS diversion_rate,

            ROUND(AVG(arr_delay), 2)
                AS mean_arrival_delay,

            ROUND(
                AVG(positive_arrival_delay_minutes),
                2
            ) AS positive_delay_per_flight,

            ROUND(
                AVG(recovered_to_on_time_flag) * 100,
                2
            ) AS recovery_rate

        FROM flights_analytical

        GROUP BY is_weekend

        ORDER BY is_weekend

    """).show(truncate=False)


    # ==========================================
    # 6. SEASON AND WEEKDAY INTERACTION
    # ==========================================

    print("\n===== SEASON AND WEEKDAY INTERACTION =====")

    spark.sql("""

        WITH interaction_metrics AS (

            SELECT

                season,

                day_of_week,

                weekday_name,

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

                season,
                day_of_week,
                weekday_name

        ),

        ranked_days AS (

            SELECT *,

                DENSE_RANK() OVER (

                    PARTITION BY season

                    ORDER BY arrival_delay_rate DESC

                ) AS delay_risk_rank

            FROM interaction_metrics

        )

        SELECT

            season,

            weekday_name,

            total_flights,

            eligible_arrivals,

            ROUND(arrival_delay_rate, 2)
                AS arrival_delay_rate,

            ROUND(cancellation_rate, 2)
                AS cancellation_rate,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay,

            delay_risk_rank

        FROM ranked_days

        ORDER BY

            CASE season

                WHEN 'Winter' THEN 1
                WHEN 'Spring' THEN 2
                WHEN 'Summer' THEN 3
                WHEN 'Autumn' THEN 4

                ELSE 5

            END,

            delay_risk_rank,
            day_of_week

    """).show(28, truncate=False)


    # ==========================================
    # SILENT INTERNAL VALIDATION
    # ==========================================

    validation = spark.sql("""

        SELECT

            COUNT(*) AS total_flights,

            COUNT(DISTINCT season)
                AS total_seasons,

            COUNT(DISTINCT weekday_name)
                AS total_weekdays,

            COUNT_IF(is_weekend = 0)
                AS weekday_flights,

            COUNT_IF(is_weekend = 1)
                AS weekend_flights,

            COUNT(DISTINCT flight_date)
                AS observed_days

        FROM flights_analytical

    """).first()

    assert validation["total_flights"] == 500000
    assert validation["total_seasons"] == 4
    assert validation["total_weekdays"] == 7
    assert validation["weekday_flights"] == 360259
    assert validation["weekend_flights"] == 139741
    assert validation["observed_days"] == 608


finally:

    spark.catalog.clearCache()

    spark.stop()
