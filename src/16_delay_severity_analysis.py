
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Delay Severity"
)


try:

    register_processed_view(spark)

    spark.catalog.cacheTable("flights_analytical")


    # ==========================================
    # 1. ARRIVAL DELAY SEVERITY DISTRIBUTION
    # ==========================================

    print("\n===== ARRIVAL DELAY SEVERITY DISTRIBUTION =====")

    spark.sql("""

        WITH severity_counts AS (

            SELECT

                arrival_severity,

                COUNT(*) AS total_flights,

                ROUND(AVG(arr_delay), 2)
                    AS mean_delay,

                PERCENTILE_APPROX(
                    arr_delay, 0.50, 10000
                ) AS median_delay,

                MIN(arr_delay) AS minimum_delay,

                MAX(arr_delay) AS maximum_delay

            FROM flights_analytical

            WHERE arrival_eligible_flag = 1

            GROUP BY arrival_severity

        ),

        totals AS (

            SELECT SUM(total_flights)
                AS eligible_flights

            FROM severity_counts

        )

        SELECT

            s.*,

            ROUND(

                s.total_flights * 100.0
                / t.eligible_flights,

                4

            ) AS flight_percentage

        FROM severity_counts s

        CROSS JOIN totals t

        ORDER BY minimum_delay

    """).show(truncate=False)


    # ==========================================
    # 2. DELAY SEVERITY BY AIRLINE
    # ==========================================

    print("\n===== DELAY SEVERITY BY AIRLINE =====")

    spark.sql("""

        SELECT

            airline_code,

            COUNT(*) AS eligible_flights,

            COUNT_IF(arr_delay < 0)
                AS early_arrivals,

            COUNT_IF(arr_delay = 0)
                AS exactly_on_time,

            COUNT_IF(arr_delay BETWEEN 1 AND 14)
                AS minor_delays,

            COUNT_IF(arr_delay BETWEEN 15 AND 59)
                AS moderate_delays,

            COUNT_IF(arr_delay BETWEEN 60 AND 119)
                AS severe_delays,

            COUNT_IF(arr_delay >= 120)
                AS extreme_delays

        FROM flights_analytical

        WHERE arrival_eligible_flag = 1

        GROUP BY airline_code

        ORDER BY airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 3. AIRLINE DELAY SEVERITY RATES
    # ==========================================

    print("\n===== AIRLINE DELAY SEVERITY RATES =====")

    spark.sql("""

        SELECT

            airline_code,

            COUNT(*) AS eligible_flights,

            ROUND(

                COUNT_IF(arr_delay BETWEEN 15 AND 59)
                * 100.0 / COUNT(*),

                2

            ) AS moderate_delay_rate,

            ROUND(

                COUNT_IF(arr_delay BETWEEN 60 AND 119)
                * 100.0 / COUNT(*),

                2

            ) AS severe_delay_rate,

            ROUND(

                COUNT_IF(arr_delay >= 120)
                * 100.0 / COUNT(*),

                2

            ) AS extreme_delay_rate,

            ROUND(

                COUNT_IF(arr_delay >= 60)
                * 100.0 / COUNT(*),

                2

            ) AS delay_60_plus_rate

        FROM flights_analytical

        WHERE arrival_eligible_flag = 1

        GROUP BY airline_code

        ORDER BY delay_60_plus_rate DESC,
                 airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 4. DELAY BURDEN BY SEVERITY
    # ==========================================

    print("\n===== DELAY BURDEN BY SEVERITY =====")

    spark.sql("""

        WITH severity_burden AS (

            SELECT

                arrival_severity,

                COUNT(*) AS late_flights,

                SUM(arr_delay)
                    AS total_delay_minutes,

                ROUND(AVG(arr_delay), 2)
                    AS mean_delay

            FROM flights_analytical

            WHERE arrival_eligible_flag = 1
              AND arr_delay > 0

            GROUP BY arrival_severity

        ),

        overall_burden AS (

            SELECT

                SUM(total_delay_minutes)
                    AS total_positive_delay,

                SUM(late_flights)
                    AS total_late_flights

            FROM severity_burden

        )

        SELECT

            s.arrival_severity,

            s.late_flights,

            ROUND(

                s.late_flights * 100.0
                / b.total_late_flights,

                4

            ) AS late_flight_share,

            s.total_delay_minutes,

            ROUND(

                s.total_delay_minutes / 60.0,

                2

            ) AS total_delay_hours,

            s.mean_delay,

            ROUND(

                s.total_delay_minutes * 100.0
                / b.total_positive_delay,

                4

            ) AS delay_burden_share

        FROM severity_burden s

        CROSS JOIN overall_burden b

        ORDER BY delay_burden_share DESC

    """).show(truncate=False)


    # ==========================================
    # 5. DEPARTURE AND ARRIVAL PERCENTILES
    # ==========================================

    print("\n===== DEPARTURE AND ARRIVAL DELAY PERCENTILES =====")

    spark.sql("""

        WITH delay_observations AS (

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

        ),

        delay_percentiles AS (

            SELECT

                delay_type,

                PERCENTILE_APPROX(

                    delay_minutes,

                    ARRAY(
                        0.25,
                        0.50,
                        0.75,
                        0.90,
                        0.95,
                        0.99
                    ),

                    10000

                ) AS percentiles

            FROM delay_observations

            GROUP BY delay_type

        )

        SELECT

            delay_type,

            percentiles[0] AS p25,
            percentiles[1] AS p50,
            percentiles[2] AS p75,
            percentiles[3] AS p90,
            percentiles[4] AS p95,
            percentiles[5] AS p99

        FROM delay_percentiles

        ORDER BY delay_type DESC

    """).show(truncate=False)


    # ==========================================
    # 6. DELAY PERCENTILES BY AIRLINE
    # ==========================================

    print("\n===== ARRIVAL DELAY PERCENTILES BY AIRLINE =====")

    spark.sql("""

        WITH airline_percentiles AS (

            SELECT

                airline_code,

                COUNT(*) AS eligible_flights,

                ROUND(AVG(arr_delay), 2)
                    AS mean_delay,

                PERCENTILE_APPROX(

                    arr_delay,

                    ARRAY(
                        0.50,
                        0.90,
                        0.95,
                        0.99
                    ),

                    10000

                ) AS percentiles

            FROM flights_analytical

            WHERE arrival_eligible_flag = 1

            GROUP BY airline_code

        )

        SELECT

            airline_code,
            eligible_flights,
            mean_delay,

            percentiles[0] AS median_delay,

            percentiles[1] AS p90_delay,

            percentiles[2] AS p95_delay,

            percentiles[3] AS p99_delay

        FROM airline_percentiles

        ORDER BY p95_delay DESC,
                 airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 7. SEVERITY BY DEPARTURE PERIOD
    # ==========================================

    print("\n===== DELAY SEVERITY BY DEPARTURE PERIOD =====")

    spark.sql("""

        SELECT

            departure_period,

            COUNT(*) AS eligible_flights,

            ROUND(AVG(arr_delay), 2)
                AS mean_arrival_delay,

            COUNT_IF(arr_delay >= 15)
                AS significant_delays,

            COUNT_IF(arr_delay >= 60)
                AS delays_60_plus,

            COUNT_IF(arr_delay >= 120)
                AS extreme_delays,

            ROUND(

                COUNT_IF(arr_delay >= 15)
                * 100.0 / COUNT(*),

                2

            ) AS significant_delay_rate,

            ROUND(

                COUNT_IF(arr_delay >= 120)
                * 100.0 / COUNT(*),

                2

            ) AS extreme_delay_rate

        FROM flights_analytical

        WHERE arrival_eligible_flag = 1

        GROUP BY departure_period

        ORDER BY significant_delay_rate DESC

    """).show(truncate=False)


    # ==========================================
    # 8. CUMULATIVE DELAY THRESHOLDS
    # ==========================================

    print("\n===== CUMULATIVE ARRIVAL DELAY THRESHOLDS =====")

    spark.sql("""

        WITH threshold_counts AS (

            SELECT

                COUNT(*) AS eligible_flights,

                COUNT_IF(arr_delay > 0) AS delay_1,

                COUNT_IF(arr_delay >= 15) AS delay_15,

                COUNT_IF(arr_delay >= 30) AS delay_30,

                COUNT_IF(arr_delay >= 60) AS delay_60,

                COUNT_IF(arr_delay >= 120) AS delay_120,

                COUNT_IF(arr_delay >= 180) AS delay_180,

                COUNT_IF(arr_delay >= 360) AS delay_360,

                COUNT_IF(arr_delay >= 720) AS delay_720,

                COUNT_IF(arr_delay >= 1440) AS delay_1440

            FROM flights_analytical

            WHERE arrival_eligible_flag = 1

        ),

        threshold_summary AS (

            SELECT

                eligible_flights,

                STACK(

                    9,

                    1, delay_1,
                    15, delay_15,
                    30, delay_30,
                    60, delay_60,
                    120, delay_120,
                    180, delay_180,
                    360, delay_360,
                    720, delay_720,
                    1440, delay_1440

                ) AS (

                    threshold_minutes,
                    affected_flights

                )

            FROM threshold_counts

        )

        SELECT

            threshold_minutes,

            affected_flights,

            ROUND(

                affected_flights * 100.0
                / eligible_flights,

                4

            ) AS percentage

        FROM threshold_summary

        ORDER BY threshold_minutes

    """).show(truncate=False)


    # ==========================================
    # SILENT INTERNAL VALIDATION
    # ==========================================

    validation = spark.sql("""

        SELECT

            COUNT(*) AS eligible_flights,

            COUNT_IF(arr_delay >= 15)
                AS delayed_flights,

            COUNT_IF(arr_delay >= 120)
                AS extreme_delays,

            SUM(positive_arrival_delay_minutes)
                AS total_positive_delay,

            COUNT_IF(
                arrival_severity IS NULL
                OR arrival_severity = 'Unknown'
            ) AS unknown_severity

        FROM flights_analytical

        WHERE arrival_eligible_flag = 1

    """).first()

    assert validation["eligible_flights"] == 489636

    assert validation["delayed_flights"] == 111704

    assert validation["extreme_delays"] == 16828

    assert validation["total_positive_delay"] == 8687668

    assert validation["unknown_severity"] == 0


finally:

    spark.catalog.clearCache()

    spark.stop()
