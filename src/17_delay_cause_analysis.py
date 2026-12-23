
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Delay Cause Analysis"
)


try:

    register_processed_view(spark)


    # ==========================================
    # 1. PREPARE DELAY CAUSE DATA
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW delay_cause_flights AS

        SELECT *,

            carrier_delay
            + weather_delay
            + nas_delay
            + security_delay
            + late_aircraft_delay
                AS attributed_delay_minutes,

            arr_delay - (

                carrier_delay
                + weather_delay
                + nas_delay
                + security_delay
                + late_aircraft_delay

            ) AS unattributed_delay_minutes

        FROM flights_analytical

        WHERE arrival_eligible_flag = 1
          AND arrival_delayed_flag = 1

    """)

    spark.catalog.cacheTable(
        "delay_cause_flights"
    )


    # ==========================================
    # 2. DELAY ATTRIBUTION RECONCILIATION
    # ==========================================

    print("\n===== DELAY ATTRIBUTION RECONCILIATION =====")

    reconciliation = spark.sql("""

        SELECT

            COUNT(*) AS significantly_delayed_flights,

            COUNT(attributed_delay_minutes)
                AS flights_with_cause_information,

            SUM(arr_delay)
                AS observed_delay_minutes,

            SUM(attributed_delay_minutes)
                AS attributed_delay_minutes,

            SUM(unattributed_delay_minutes)
                AS unattributed_delay_minutes,

            COUNT_IF(delay_cause_mismatch_flag = 1)
                AS mismatched_records,

            ROUND(

                SUM(attributed_delay_minutes)
                * 100.0 / SUM(arr_delay),

                4

            ) AS attribution_coverage_percentage

        FROM delay_cause_flights

    """)

    reconciliation.show(
        vertical=True,
        truncate=False
    )


    # ==========================================
    # 3. TRANSFORM CAUSES INTO LONG FORMAT
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW delay_causes_long AS

        SELECT

            flight_date,
            month_start,
            airline_code,
            season,
            departure_period,
            arrival_severity,
            delay_cause,
            cause_minutes

        FROM delay_cause_flights

        LATERAL VIEW STACK(

            5,

            'Carrier', carrier_delay,

            'Weather', weather_delay,

            'NAS', nas_delay,

            'Security', security_delay,

            'Late Aircraft', late_aircraft_delay

        ) causes AS delay_cause, cause_minutes

    """)

    spark.catalog.cacheTable(
        "delay_causes_long"
    )


    # ==========================================
    # 4. OVERALL DELAY CAUSE CONTRIBUTION
    # ==========================================

    print("\n===== OVERALL DELAY CAUSE CONTRIBUTION =====")

    spark.sql("""

        WITH cause_summary AS (

            SELECT

                delay_cause,

                COUNT(cause_minutes)
                    AS available_observations,

                COUNT_IF(cause_minutes > 0)
                    AS affected_flights,

                SUM(cause_minutes)
                    AS total_delay_minutes,

                AVG(

                    CASE
                        WHEN cause_minutes > 0
                        THEN cause_minutes
                    END

                ) AS mean_affected_delay,

                MAX(cause_minutes)
                    AS maximum_delay

            FROM delay_causes_long

            GROUP BY delay_cause

        ),

        cause_totals AS (

            SELECT

                SUM(total_delay_minutes)
                    AS total_attributed_minutes

            FROM cause_summary

        )

        SELECT

            c.delay_cause,

            c.affected_flights,

            ROUND(

                c.affected_flights * 100.0
                / NULLIF(c.available_observations, 0),

                2

            ) AS affected_flight_percentage,

            c.total_delay_minutes,

            ROUND(c.total_delay_minutes / 60.0, 2)
                AS total_delay_hours,

            ROUND(c.mean_affected_delay, 2)
                AS mean_affected_delay,

            c.maximum_delay,

            ROUND(

                c.total_delay_minutes * 100.0
                / NULLIF(t.total_attributed_minutes, 0),

                4

            ) AS attributed_delay_share

        FROM cause_summary c

        CROSS JOIN cause_totals t

        ORDER BY total_delay_minutes DESC

    """).show(truncate=False)


    # ==========================================
    # 5. MULTIPLE DELAY CAUSES
    # ==========================================

    print("\n===== NUMBER OF REPORTED DELAY CAUSES =====")

    spark.sql("""

        WITH cause_counts AS (

            SELECT

                CASE WHEN carrier_delay > 0
                    THEN 1 ELSE 0 END

                + CASE WHEN weather_delay > 0
                    THEN 1 ELSE 0 END

                + CASE WHEN nas_delay > 0
                    THEN 1 ELSE 0 END

                + CASE WHEN security_delay > 0
                    THEN 1 ELSE 0 END

                + CASE WHEN late_aircraft_delay > 0
                    THEN 1 ELSE 0 END

                    AS positive_cause_count

            FROM delay_cause_flights

            WHERE attributed_delay_minutes IS NOT NULL

        )

        SELECT

            positive_cause_count,

            COUNT(*) AS total_flights,

            ROUND(

                COUNT(*) * 100.0 /
                SUM(COUNT(*)) OVER (),

                4

            ) AS percentage

        FROM cause_counts

        GROUP BY positive_cause_count

        ORDER BY positive_cause_count

    """).show(truncate=False)


    # ==========================================
    # 6. DELAY CAUSE MINUTES BY AIRLINE
    # ==========================================

    print("\n===== DELAY CAUSE MINUTES BY AIRLINE =====")

    spark.sql("""

        SELECT

            airline_code,

            COUNT(*) AS delayed_flights,

            SUM(carrier_delay)
                AS carrier_minutes,

            SUM(weather_delay)
                AS weather_minutes,

            SUM(nas_delay)
                AS nas_minutes,

            SUM(security_delay)
                AS security_minutes,

            SUM(late_aircraft_delay)
                AS late_aircraft_minutes,

            SUM(attributed_delay_minutes)
                AS total_attributed_minutes,

            SUM(unattributed_delay_minutes)
                AS unattributed_minutes

        FROM delay_cause_flights

        GROUP BY airline_code

        ORDER BY total_attributed_minutes DESC

    """).show(14, truncate=False)


    # ==========================================
    # 7. DOMINANT DELAY CAUSE BY AIRLINE
    # ==========================================

    print("\n===== DOMINANT DELAY CAUSE BY AIRLINE =====")

    spark.sql("""

        WITH airline_causes AS (

            SELECT

                airline_code,
                delay_cause,

                SUM(cause_minutes)
                    AS cause_delay_minutes

            FROM delay_causes_long

            GROUP BY airline_code, delay_cause

        ),

        ranked_causes AS (

            SELECT *,

                DENSE_RANK() OVER (

                    PARTITION BY airline_code

                    ORDER BY cause_delay_minutes DESC

                ) AS cause_rank,

                SUM(cause_delay_minutes) OVER (

                    PARTITION BY airline_code

                ) AS airline_attributed_minutes

            FROM airline_causes

        )

        SELECT

            airline_code,

            delay_cause AS dominant_delay_cause,

            cause_delay_minutes,

            airline_attributed_minutes,

            ROUND(

                cause_delay_minutes * 100.0
                / NULLIF(airline_attributed_minutes, 0),

                2

            ) AS dominant_cause_share

        FROM ranked_causes

        WHERE cause_rank = 1

        ORDER BY dominant_cause_share DESC,
                 airline_code

    """).show(70, truncate=False)


    # ==========================================
    # 8. MONTHLY DELAY CAUSE DISTRIBUTION
    # ==========================================

    print("\n===== MONTHLY DELAY CAUSE DISTRIBUTION =====")

    spark.sql("""

        SELECT

            month_start,

            COUNT(*) AS delayed_flights,

            SUM(carrier_delay)
                AS carrier_minutes,

            SUM(weather_delay)
                AS weather_minutes,

            SUM(nas_delay)
                AS nas_minutes,

            SUM(security_delay)
                AS security_minutes,

            SUM(late_aircraft_delay)
                AS late_aircraft_minutes,

            SUM(unattributed_delay_minutes)
                AS unattributed_minutes

        FROM delay_cause_flights

        GROUP BY month_start

        ORDER BY month_start

    """).show(20, truncate=False)


    # ==========================================
    # 9. DELAY CAUSES BY SEVERITY
    # ==========================================

    print("\n===== DELAY CAUSES BY ARRIVAL SEVERITY =====")

    spark.sql("""

        SELECT

            arrival_severity,

            COUNT(*) AS delayed_flights,

            SUM(carrier_delay)
                AS carrier_minutes,

            SUM(weather_delay)
                AS weather_minutes,

            SUM(nas_delay)
                AS nas_minutes,

            SUM(security_delay)
                AS security_minutes,

            SUM(late_aircraft_delay)
                AS late_aircraft_minutes,

            SUM(unattributed_delay_minutes)
                AS unattributed_minutes

        FROM delay_cause_flights

        GROUP BY arrival_severity

        ORDER BY MIN(arr_delay)

    """).show(truncate=False)


    # ==========================================
    # SILENT INTERNAL VALIDATION
    # ==========================================

    result = reconciliation.first()

    assert result[
        "significantly_delayed_flights"
    ] == 111704

    assert result[
        "flights_with_cause_information"
    ] == 111704

    assert result[
        "observed_delay_minutes"
    ] == 8204120

    assert result[
        "attributed_delay_minutes"
    ] == 8203187

    assert result[
        "unattributed_delay_minutes"
    ] == 933

    assert result["mismatched_records"] == 5

    assert (

        result["attributed_delay_minutes"]

        + result["unattributed_delay_minutes"]

        == result["observed_delay_minutes"]

    )

    assert spark.sql("""

        SELECT COUNT(*) AS total_rows

        FROM delay_causes_long

    """).first()["total_rows"] == 558520


finally:

    spark.catalog.clearCache()

    spark.stop()
