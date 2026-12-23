
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Cancellation and Diversion"
)


try:

    register_processed_view(spark)

    spark.catalog.cacheTable("flights_analytical")


    # ==========================================
    # 1. CANCELLATION REASON DISTRIBUTION
    # ==========================================

    print("\n===== CANCELLATION REASON DISTRIBUTION =====")

    spark.sql("""

        WITH reason_counts AS (

            SELECT

                cancellation_code,

                COALESCE(
                    cancellation_reason,
                    'Unknown'
                ) AS cancellation_reason,

                COUNT(*) AS cancelled_flights

            FROM flights_analytical

            WHERE flight_outcome = 'Cancelled'

            GROUP BY
                cancellation_code,
                COALESCE(cancellation_reason, 'Unknown')

        ),

        cancellation_total AS (

            SELECT
                SUM(cancelled_flights)
                    AS total_cancellations

            FROM reason_counts

        )

        SELECT

            r.cancellation_code,
            r.cancellation_reason,
            r.cancelled_flights,

            ROUND(

                r.cancelled_flights * 100.0
                / NULLIF(t.total_cancellations, 0),

                4

            ) AS cancellation_share_percentage

        FROM reason_counts r

        CROSS JOIN cancellation_total t

        ORDER BY cancelled_flights DESC

    """).show(truncate=False)


    # ==========================================
    # 2. CANCELLATION REASONS BY AIRLINE
    # ==========================================

    print("\n===== CANCELLATION REASONS BY AIRLINE =====")

    spark.sql("""

        SELECT

            airline_code,

            COUNT(*) AS total_cancellations,

            COUNT_IF(cancellation_code = 'A')
                AS carrier_cancellations,

            COUNT_IF(cancellation_code = 'B')
                AS weather_cancellations,

            COUNT_IF(cancellation_code = 'C')
                AS nas_cancellations,

            COUNT_IF(cancellation_code = 'D')
                AS security_cancellations,

            COUNT_IF(

                cancellation_code IS NULL

                OR cancellation_code NOT IN (
                    'A', 'B', 'C', 'D'
                )

            ) AS unknown_cancellations,

            ROUND(

                COUNT_IF(cancellation_code = 'B')
                * 100.0 / COUNT(*),

                2

            ) AS weather_share_percentage

        FROM flights_analytical

        WHERE flight_outcome = 'Cancelled'

        GROUP BY airline_code

        ORDER BY total_cancellations DESC

    """).show(14, truncate=False)


    # ==========================================
    # 3. REASON-SPECIFIC CANCELLATION RATES
    # ==========================================

    print("\n===== REASON-SPECIFIC CANCELLATION RATES =====")

    spark.sql("""

        SELECT

            airline_code,

            COUNT(*) AS total_flights,

            ROUND(

                COUNT_IF(

                    flight_outcome = 'Cancelled'
                    AND cancellation_code = 'A'

                ) * 100.0 / COUNT(*),

                4

            ) AS carrier_cancellation_rate,

            ROUND(

                COUNT_IF(

                    flight_outcome = 'Cancelled'
                    AND cancellation_code = 'B'

                ) * 100.0 / COUNT(*),

                4

            ) AS weather_cancellation_rate,

            ROUND(

                COUNT_IF(

                    flight_outcome = 'Cancelled'
                    AND cancellation_code = 'C'

                ) * 100.0 / COUNT(*),

                4

            ) AS nas_cancellation_rate,

            ROUND(

                COUNT_IF(

                    flight_outcome = 'Cancelled'
                    AND cancellation_code = 'D'

                ) * 100.0 / COUNT(*),

                4

            ) AS security_cancellation_rate

        FROM flights_analytical

        GROUP BY airline_code

        ORDER BY weather_cancellation_rate DESC

    """).show(14, truncate=False)


    # ==========================================
    # 4. MONTHLY FLIGHT DISRUPTIONS
    # ==========================================

    print("\n===== MONTHLY FLIGHT DISRUPTIONS =====")

    spark.sql("""

        SELECT

            month_start,

            COUNT(*) AS total_flights,

            COUNT_IF(flight_outcome = 'Cancelled')
                AS cancelled_flights,

            COUNT_IF(flight_outcome = 'Diverted')
                AS diverted_flights,

            COUNT_IF(

                flight_outcome IN (
                    'Cancelled', 'Diverted'
                )

            ) AS disrupted_flights,

            ROUND(

                COUNT_IF(flight_outcome = 'Cancelled')
                * 100.0 / COUNT(*),

                4

            ) AS cancellation_rate,

            ROUND(

                COUNT_IF(flight_outcome = 'Diverted')
                * 100.0 / COUNT(*),

                4

            ) AS diversion_rate,

            ROUND(

                COUNT_IF(

                    flight_outcome IN (
                        'Cancelled', 'Diverted'
                    )

                ) * 100.0 / COUNT(*),

                4

            ) AS disruption_rate

        FROM flights_analytical

        GROUP BY month_start

        ORDER BY month_start

    """).show(20, truncate=False)


    # ==========================================
    # 5. MONTHLY CANCELLATION REASONS
    # ==========================================

    print("\n===== MONTHLY CANCELLATION REASONS =====")

    spark.sql("""

        SELECT

            month_start,

            COUNT(*) AS total_cancellations,

            COUNT_IF(cancellation_code = 'A')
                AS carrier,

            COUNT_IF(cancellation_code = 'B')
                AS weather,

            COUNT_IF(cancellation_code = 'C')
                AS nas,

            COUNT_IF(cancellation_code = 'D')
                AS security,

            COUNT_IF(

                cancellation_code IS NULL

                OR cancellation_code NOT IN (
                    'A', 'B', 'C', 'D'
                )

            ) AS unknown

        FROM flights_analytical

        WHERE flight_outcome = 'Cancelled'

        GROUP BY month_start

        ORDER BY month_start

    """).show(20, truncate=False)


    # ==========================================
    # 6. DISRUPTIONS BY DEPARTURE PERIOD
    # ==========================================

    print("\n===== DISRUPTIONS BY DEPARTURE PERIOD =====")

    spark.sql("""

        SELECT

            departure_period,

            COUNT(*) AS total_flights,

            COUNT_IF(flight_outcome = 'Cancelled')
                AS cancelled_flights,

            COUNT_IF(flight_outcome = 'Diverted')
                AS diverted_flights,

            ROUND(

                COUNT_IF(flight_outcome = 'Cancelled')
                * 100.0 / COUNT(*),

                4

            ) AS cancellation_rate,

            ROUND(

                COUNT_IF(flight_outcome = 'Diverted')
                * 100.0 / COUNT(*),

                4

            ) AS diversion_rate

        FROM flights_analytical

        GROUP BY departure_period

        ORDER BY cancellation_rate DESC

    """).show(truncate=False)


    # ==========================================
    # 7. DIVERTED FLIGHT CHARACTERISTICS
    # ==========================================

    print("\n===== DIVERTED FLIGHT CHARACTERISTICS =====")

    spark.sql("""

        SELECT

            COUNT(*) AS diverted_flights,

            ROUND(AVG(distance), 2)
                AS mean_distance,

            ROUND(AVG(dep_delay), 2)
                AS mean_departure_delay,

            COUNT_IF(dep_del15 = 1)
                AS significantly_delayed_departures,

            COUNT(arr_time)
                AS available_arrival_times,

            COUNT_IF(arr_time IS NULL)
                AS missing_arrival_times,

            COUNT_IF(arr_delay IS NULL)
                AS missing_arrival_delays

        FROM flights_analytical

        WHERE flight_outcome = 'Diverted'

    """).show(vertical=True, truncate=False)


    # ==========================================
    # 8. CANCELLED FLIGHT CHARACTERISTICS
    # ==========================================

    print("\n===== CANCELLED FLIGHT CHARACTERISTICS =====")

    spark.sql("""

        SELECT

            COUNT(*) AS cancelled_flights,

            COUNT(dep_time)
                AS available_departure_times,

            COUNT_IF(dep_time IS NULL)
                AS missing_departure_times,

            COUNT(dep_delay)
                AS available_departure_delays,

            COUNT_IF(dep_delay IS NULL)
                AS missing_departure_delays,

            ROUND(AVG(dep_delay), 2)
                AS mean_available_departure_delay

        FROM flights_analytical

        WHERE flight_outcome = 'Cancelled'

    """).show(vertical=True, truncate=False)


    # Silent internal validation

    totals = spark.sql("""

        SELECT

            COUNT_IF(flight_outcome = 'Cancelled')
                AS cancelled,

            COUNT_IF(flight_outcome = 'Diverted')
                AS diverted,

            COUNT_IF(

                flight_outcome IN (
                    'Cancelled', 'Diverted'
                )

            ) AS disrupted

        FROM flights_analytical

    """).first()

    assert totals["cancelled"] == 8884
    assert totals["diverted"] == 1480
    assert totals["disrupted"] == 10364


finally:

    spark.catalog.clearCache()
    spark.stop()
