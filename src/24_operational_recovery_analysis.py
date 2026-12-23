
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Operational Recovery"
)


try:

    register_processed_view(spark)


    # ==========================================
    # 1. PREPARE OPERATIONAL RECOVERY VIEW
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW recovery_flights AS

        SELECT *,

            CASE

                WHEN dep_del15 = 0
                     AND arrival_delayed_flag = 0
                    THEN 'Remained On Time'

                WHEN dep_del15 = 0
                     AND arrival_delayed_flag = 1
                    THEN 'Newly Delayed'

                WHEN dep_del15 = 1
                     AND arrival_delayed_flag = 0
                    THEN 'Recovered To On Time'

                WHEN dep_del15 = 1
                     AND arrival_delayed_flag = 1
                    THEN 'Remained Delayed'

                ELSE 'Unknown'

            END AS recovery_transition,

            CASE

                WHEN dep_delay < 0
                    THEN 'Early Departure'

                WHEN dep_delay = 0
                    THEN 'Exactly On Time'

                WHEN dep_delay BETWEEN 1 AND 14
                    THEN 'Minor Delay'

                WHEN dep_delay BETWEEN 15 AND 29
                    THEN '15-29 Minutes'

                WHEN dep_delay BETWEEN 30 AND 59
                    THEN '30-59 Minutes'

                WHEN dep_delay BETWEEN 60 AND 119
                    THEN '60-119 Minutes'

                WHEN dep_delay >= 120
                    THEN '120+ Minutes'

                ELSE 'Unknown'

            END AS departure_delay_band

        FROM flights_analytical

        WHERE arrival_eligible_flag = 1

          AND dep_del15 IN (0, 1)

          AND dep_delay IS NOT NULL

    """)

    spark.catalog.cacheTable("recovery_flights")


    # ==========================================
    # 2. OPERATIONAL TRANSITION MATRIX
    # ==========================================

    print("\n===== OPERATIONAL TRANSITION MATRIX =====")

    spark.sql("""

        SELECT

            dep_del15 AS departure_delayed,

            COUNT(*) AS total_flights,

            COUNT_IF(arrival_delayed_flag = 0)
                AS on_time_arrivals,

            COUNT_IF(arrival_delayed_flag = 1)
                AS delayed_arrivals,

            ROUND(
                AVG(arrival_on_time_flag) * 100,
                4
            ) AS on_time_probability_pct,

            ROUND(
                AVG(arrival_delayed_flag) * 100,
                4
            ) AS delay_probability_pct

        FROM recovery_flights

        GROUP BY dep_del15

        ORDER BY dep_del15

    """).show(truncate=False)


    # ==========================================
    # 3. RECOVERY TRANSITION DISTRIBUTION
    # ==========================================

    print("\n===== RECOVERY TRANSITION DISTRIBUTION =====")

    spark.sql("""

        WITH transition_metrics AS (

            SELECT

                recovery_transition,

                COUNT(*) AS total_flights,

                AVG(dep_delay)
                    AS mean_departure_delay,

                AVG(arr_delay)
                    AS mean_arrival_delay,

                AVG(delay_recovery_minutes)
                    AS mean_recovery,

                SUM(positive_arrival_delay_minutes)
                    AS total_positive_delay

            FROM recovery_flights

            GROUP BY recovery_transition

        ),

        overall AS (

            SELECT SUM(total_flights)
                AS eligible_flights

            FROM transition_metrics

        )

        SELECT

            t.recovery_transition,

            t.total_flights,

            ROUND(

                t.total_flights * 100.0
                / o.eligible_flights,

                4

            ) AS flight_percentage,

            ROUND(t.mean_departure_delay, 2)
                AS mean_departure_delay,

            ROUND(t.mean_arrival_delay, 2)
                AS mean_arrival_delay,

            ROUND(t.mean_recovery, 2)
                AS mean_recovery_minutes,

            t.total_positive_delay

        FROM transition_metrics t

        CROSS JOIN overall o

        ORDER BY total_flights DESC

    """).show(truncate=False)


    # ==========================================
    # 4. RECOVERY BY INITIAL DEPARTURE DELAY
    # ==========================================

    print("\n===== RECOVERY BY INITIAL DEPARTURE DELAY =====")

    spark.sql("""

        SELECT

            departure_delay_band,

            COUNT(*) AS eligible_flights,

            COUNT_IF(arrival_delayed_flag = 0)
                AS on_time_arrivals,

            COUNT_IF(arrival_delayed_flag = 1)
                AS delayed_arrivals,

            ROUND(
                AVG(arrival_on_time_flag) * 100,
                2
            ) AS on_time_arrival_rate,

            ROUND(AVG(dep_delay), 2)
                AS mean_departure_delay,

            ROUND(AVG(arr_delay), 2)
                AS mean_arrival_delay,

            ROUND(AVG(delay_recovery_minutes), 2)
                AS mean_recovery_minutes

        FROM recovery_flights

        GROUP BY departure_delay_band

        ORDER BY MIN(dep_delay)

    """).show(truncate=False)


    # ==========================================
    # 5. DELAY TRANSITIONS BY AIRLINE
    # ==========================================

    print("\n===== DELAY TRANSITIONS BY AIRLINE =====")

    spark.sql("""

        SELECT

            airline_code,

            COUNT_IF(
                recovery_transition = 'Remained On Time'
            ) AS remained_on_time,

            COUNT_IF(
                recovery_transition = 'Newly Delayed'
            ) AS newly_delayed,

            COUNT_IF(
                recovery_transition = 'Recovered To On Time'
            ) AS recovered_to_on_time,

            COUNT_IF(
                recovery_transition = 'Remained Delayed'
            ) AS remained_delayed,

            ROUND(

                COUNT_IF(
                    recovery_transition = 'Newly Delayed'
                ) * 100.0

                / NULLIF(
                    COUNT_IF(dep_del15 = 0),
                    0
                ),

                2

            ) AS newly_delayed_rate,

            ROUND(

                COUNT_IF(
                    recovery_transition = 'Recovered To On Time'
                ) * 100.0

                / NULLIF(
                    COUNT_IF(dep_del15 = 1),
                    0
                ),

                2

            ) AS recovery_rate

        FROM recovery_flights

        GROUP BY airline_code

        ORDER BY recovery_rate DESC,
                 airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 6. RECOVERY BY INITIAL DELAY AND DISTANCE
    # ==========================================

    print("\n===== INITIAL DELAY AND DISTANCE INTERACTION =====")

    spark.sql("""

        SELECT

            distance_band,

            departure_delay_band,

            COUNT(*) AS delayed_departures,

            COUNT_IF(arrival_delayed_flag = 0)
                AS recovered_flights,

            ROUND(
                AVG(recovered_to_on_time_flag) * 100,
                2
            ) AS recovery_rate,

            ROUND(
                AVG(delay_recovery_minutes),
                2
            ) AS mean_recovery_minutes,

            CASE

                WHEN COUNT(*) >= 100
                    THEN 'Supported'

                ELSE 'Limited Sample'

            END AS sample_status

        FROM recovery_flights

        WHERE dep_del15 = 1

        GROUP BY
            distance_band,
            departure_delay_band

        ORDER BY

            CASE distance_band

                WHEN 'Short Distance' THEN 1
                WHEN 'Medium Distance' THEN 2
                WHEN 'Long Distance' THEN 3
                WHEN 'Very Long Distance' THEN 4

                ELSE 5

            END,

            MIN(dep_delay)

    """).show(16, truncate=False)


    # ==========================================
    # 7. MONTHLY OPERATIONAL RECOVERY
    # ==========================================

    print("\n===== MONTHLY OPERATIONAL RECOVERY =====")

    spark.sql("""

        SELECT

            month_start,

            COUNT_IF(dep_del15 = 1)
                AS delayed_departures,

            COUNT_IF(
                recovery_transition = 'Recovered To On Time'
            ) AS recovered_flights,

            ROUND(
                AVG(recovered_to_on_time_flag) * 100,
                2
            ) AS recovery_rate,

            ROUND(

                COUNT_IF(
                    recovery_transition = 'Newly Delayed'
                ) * 100.0

                / NULLIF(
                    COUNT_IF(dep_del15 = 0),
                    0
                ),

                2

            ) AS newly_delayed_rate,

            ROUND(
                AVG(delay_recovery_minutes),
                2
            ) AS mean_recovery_minutes

        FROM recovery_flights

        GROUP BY month_start

        ORDER BY month_start

    """).show(20, truncate=False)


    # ==========================================
    # 8. ARRIVAL ARITHMETIC SENSITIVITY ANALYSIS
    # ==========================================

    print("\n===== RECOVERY SENSITIVITY ANALYSIS =====")

    spark.sql("""

        WITH sensitivity_data AS (

            SELECT

                'All Eligible Flights'
                    AS analysis_population,

                arrival_delayed_flag,
                recovered_to_on_time_flag,
                delay_recovery_minutes

            FROM recovery_flights

            UNION ALL

            SELECT

                'Exclude Arithmetic Mismatches'
                    AS analysis_population,

                arrival_delayed_flag,
                recovered_to_on_time_flag,
                delay_recovery_minutes

            FROM recovery_flights

            WHERE arrival_arithmetic_mismatch_flag = 0

        )

        SELECT

            analysis_population,

            COUNT(*) AS eligible_flights,

            COUNT_IF(arrival_delayed_flag = 1)
                AS delayed_arrivals,

            ROUND(
                AVG(arrival_delayed_flag) * 100,
                6
            ) AS arrival_delay_rate,

            COUNT(recovered_to_on_time_flag)
                AS delayed_departures,

            COUNT_IF(recovered_to_on_time_flag = 1)
                AS recovered_flights,

            ROUND(
                AVG(recovered_to_on_time_flag) * 100,
                6
            ) AS recovery_rate,

            ROUND(
                AVG(delay_recovery_minutes),
                6
            ) AS mean_recovery_minutes

        FROM sensitivity_data

        GROUP BY analysis_population

        ORDER BY eligible_flights DESC

    """).show(truncate=False)


    # ==========================================
    # 9. SCHEDULED VS ACTUAL DURATION CONSISTENCY
    # ==========================================

    print("\n===== RECOVERY AND DURATION CONSISTENCY =====")

    spark.sql("""

        SELECT

            COUNT(*) AS eligible_flights,

            ROUND(
                AVG(delay_recovery_minutes),
                6
            ) AS observed_mean_recovery,

            ROUND(

                AVG(
                    sched_elapsed_time
                    - actual_elapsed_time
                ),

                6

            ) AS mean_duration_difference,

            COUNT_IF(

                delay_recovery_minutes <>

                sched_elapsed_time
                - actual_elapsed_time

            ) AS arithmetic_mismatches,

            ROUND(

                AVG(

                    ABS(

                        delay_recovery_minutes
                        - (

                            sched_elapsed_time
                            - actual_elapsed_time

                        )

                    )

                ),

                6

            ) AS mean_absolute_difference

        FROM recovery_flights

        WHERE sched_elapsed_time > 0
          AND actual_elapsed_time > 0

    """).show(vertical=True, truncate=False)


    # Silent internal validation

    validation = spark.sql("""

        SELECT

            COUNT(*) AS eligible_flights,

            COUNT_IF(
                recovery_transition = 'Remained On Time'
            ) AS remained_on_time,

            COUNT_IF(
                recovery_transition = 'Newly Delayed'
            ) AS newly_delayed,

            COUNT_IF(
                recovery_transition = 'Recovered To On Time'
            ) AS recovered,

            COUNT_IF(
                recovery_transition = 'Remained Delayed'
            ) AS remained_delayed,

            COUNT_IF(
                recovery_transition = 'Unknown'
            ) AS unknown

        FROM recovery_flights

    """).first()

    assert validation["eligible_flights"] == 489636
    assert validation["remained_on_time"] == 356473
    assert validation["newly_delayed"] == 22562
    assert validation["recovered"] == 21459
    assert validation["remained_delayed"] == 89142
    assert validation["unknown"] == 0


finally:

    spark.catalog.clearCache()

    spark.stop()
