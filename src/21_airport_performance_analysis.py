
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Airport Performance"
)

MINIMUM_SUPPORT = 500


try:

    register_processed_view(spark)


    # ==========================================
    # 1. AIRPORT ENDPOINT TRANSFORMATION
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW airport_endpoints AS

        SELECT

            airport_role,
            airport_code,
            airport_city,
            airport_state,
            connected_airport,

            flight_date,
            airline_code,
            flight_outcome,
            cancelled,
            diverted,
            arrival_eligible_flag,
            dep_del15,
            dep_delay,
            arr_delay,
            arrival_delayed_flag,
            extreme_arrival_delay_flag,
            positive_arrival_delay_minutes,
            delay_recovery_minutes

        FROM flights_analytical

        LATERAL VIEW STACK(

            2,

            'Origin',
            origin,
            origin_city,
            origin_state,
            dest,

            'Destination',
            dest,
            dest_city,
            dest_state,
            origin

        ) airports AS

            airport_role,
            airport_code,
            airport_city,
            airport_state,
            connected_airport

    """)

    spark.catalog.cacheTable("airport_endpoints")


    # ==========================================
    # 2. AIRPORT METADATA STANDARDISATION
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW airport_metadata AS

        WITH metadata_counts AS (

            SELECT

                airport_code,
                airport_city,
                airport_state,

                COUNT(*) AS observations

            FROM airport_endpoints

            GROUP BY

                airport_code,
                airport_city,
                airport_state

        ),

        ranked_metadata AS (

            SELECT *,

                ROW_NUMBER() OVER (

                    PARTITION BY airport_code

                    ORDER BY observations DESC,
                             airport_city,
                             airport_state

                ) AS metadata_rank,

                COUNT(*) OVER (

                    PARTITION BY airport_code

                ) AS metadata_variants

            FROM metadata_counts

        )

        SELECT

            airport_code,
            airport_city,
            airport_state,
            observations,
            metadata_variants

        FROM ranked_metadata

        WHERE metadata_rank = 1

    """)


    print("\n===== AIRPORT NETWORK COVERAGE =====")

    spark.sql("""

        SELECT

            COUNT(DISTINCT airport_code)
                AS unique_airports,

            COUNT(DISTINCT airport_state)
                AS unique_state_codes,

            COUNT_IF(metadata_variants > 1)
                AS airports_with_metadata_variants

        FROM airport_metadata

    """).show(truncate=False)


    # ==========================================
    # 3. AIRPORT PERFORMANCE AGGREGATION
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW airport_metrics AS

        SELECT

            airport_role,
            airport_code,

            COUNT(*) AS total_flights,

            COUNT(DISTINCT connected_airport)
                AS connected_airports,

            COUNT(DISTINCT airline_code)
                AS operating_airlines,

            COUNT_IF(cancelled = 1)
                AS cancelled_flights,

            COUNT_IF(diverted = 1)
                AS diverted_flights,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_arrivals,

            COUNT_IF(

                arrival_eligible_flag = 1
                AND dep_del15 IN (0, 1)

            ) AS eligible_departures,

            COUNT_IF(

                arrival_eligible_flag = 1
                AND dep_del15 = 1

            ) AS delayed_departures,

            COUNT_IF(arrival_delayed_flag = 1)
                AS delayed_arrivals,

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

            AVG(cancelled) * 100
                AS cancellation_rate,

            AVG(diverted) * 100
                AS diversion_rate,

            AVG(arrival_delayed_flag) * 100
                AS arrival_delay_rate,

            AVG(extreme_arrival_delay_flag) * 100
                AS extreme_delay_rate,

            SUM(positive_arrival_delay_minutes)
                AS total_positive_delay,

            AVG(positive_arrival_delay_minutes)
                AS positive_delay_per_flight,

            AVG(delay_recovery_minutes)
                AS mean_recovery

        FROM airport_endpoints

        GROUP BY airport_role, airport_code

    """)


    # ==========================================
    # 4. JOIN AIRPORT METADATA WITH PERFORMANCE
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW airport_performance AS

        SELECT

            a.*,

            m.airport_city,
            m.airport_state,

            a.delayed_departures * 100.0
                / NULLIF(a.eligible_departures, 0)
                AS departure_delay_rate,

            (a.cancelled_flights + a.diverted_flights)
                * 100.0 / NULLIF(a.total_flights, 0)
                AS disruption_rate,

            CASE

                WHEN a.airport_role = 'Origin'
                    THEN a.eligible_departures

                ELSE a.eligible_arrivals

            END AS eligible_observations,

            CASE

                WHEN a.airport_role = 'Origin'

                THEN a.delayed_departures * 100.0
                     / NULLIF(a.eligible_departures, 0)

                ELSE a.arrival_delay_rate

            END AS airport_delay_rate

        FROM airport_metrics a

        INNER JOIN airport_metadata m

            ON a.airport_code = m.airport_code

    """)

    spark.catalog.cacheTable("airport_performance")


    # ==========================================
    # 5. BUSIEST AIRPORTS
    # ==========================================

    for role in ["Origin", "Destination"]:

        print(f"\n===== TOP 15 {role.upper()} AIRPORTS =====")

        spark.sql(f"""

            SELECT

                airport_code,
                airport_city,
                airport_state,
                total_flights,
                connected_airports,
                operating_airlines

            FROM airport_performance

            WHERE airport_role = '{role}'

            ORDER BY total_flights DESC,
                     airport_code

            LIMIT 15

        """).show(15, truncate=False)


    # ==========================================
    # 6. AIRPORT RELIABILITY RANKINGS
    # ==========================================

    for role in ["Origin", "Destination"]:

        for direction, description in [
            ("DESC", "HIGHEST"),
            ("ASC", "LOWEST")
        ]:

            print(
                f"\n===== {description} DELAY RATE "
                f"- {role.upper()} AIRPORTS ====="
            )

            spark.sql(f"""

                SELECT

                    airport_code,
                    airport_city,
                    airport_state,
                    total_flights,
                    eligible_observations,

                    ROUND(airport_delay_rate, 2)
                        AS delay_rate,

                    ROUND(100 - airport_delay_rate, 2)
                        AS on_time_rate,

                    ROUND(

                        CASE

                            WHEN airport_role = 'Origin'
                                THEN mean_departure_delay

                            ELSE mean_arrival_delay

                        END,

                        2

                    ) AS mean_delay

                FROM airport_performance

                WHERE airport_role = '{role}'

                  AND eligible_observations
                      >= {MINIMUM_SUPPORT}

                ORDER BY airport_delay_rate {direction},
                         airport_code

                LIMIT 15

            """).show(15, truncate=False)


    # ==========================================
    # 7. AIRPORT DISRUPTION PERFORMANCE
    # ==========================================

    for role in ["Origin", "Destination"]:

        print(
            f"\n===== HIGHEST DISRUPTION RATES "
            f"- {role.upper()} AIRPORTS ====="
        )

        spark.sql(f"""

            SELECT

                airport_code,
                airport_city,
                total_flights,
                cancelled_flights,
                diverted_flights,

                ROUND(cancellation_rate, 2)
                    AS cancellation_rate,

                ROUND(diversion_rate, 2)
                    AS diversion_rate,

                ROUND(disruption_rate, 2)
                    AS disruption_rate

            FROM airport_performance

            WHERE airport_role = '{role}'

              AND total_flights >= {MINIMUM_SUPPORT}

            ORDER BY disruption_rate DESC,
                     airport_code

            LIMIT 15

        """).show(15, truncate=False)


    # ==========================================
    # 8. ARRIVAL DELAY BURDEN BY AIRPORT
    # ==========================================

    print("\n===== HIGHEST AIRPORT ARRIVAL DELAY BURDEN =====")

    spark.sql("""

        SELECT

            airport_code,
            airport_city,
            eligible_arrivals,

            total_positive_delay,

            ROUND(total_positive_delay / 60.0, 2)
                AS total_delay_hours,

            ROUND(positive_delay_per_flight, 2)
                AS delay_minutes_per_flight,

            ROUND(extreme_delay_rate, 2)
                AS extreme_delay_rate

        FROM airport_performance

        WHERE airport_role = 'Destination'

        ORDER BY total_positive_delay DESC,
                 airport_code

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 9. AIRPORT CONNECTIVITY
    # ==========================================

    print("\n===== TOP 15 ORIGIN AIRPORTS BY CONNECTIVITY =====")

    spark.sql("""

        SELECT

            airport_code,
            airport_city,
            airport_state,
            connected_airports,
            operating_airlines,
            total_flights,

            ROUND(departure_delay_rate, 2)
                AS departure_delay_rate

        FROM airport_performance

        WHERE airport_role = 'Origin'

        ORDER BY connected_airports DESC,
                 total_flights DESC,
                 airport_code

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 10. AIRPORT BENCHMARK COMPARISON
    # ==========================================

    print("\n===== AIRPORT BENCHMARK COMPARISON =====")

    spark.sql(f"""

        WITH benchmarks AS (

            SELECT

                airport_role,

                SUM(

                    CASE

                        WHEN airport_role = 'Origin'
                            THEN delayed_departures

                        ELSE delayed_arrivals

                    END

                ) * 100.0

                / NULLIF(
                    SUM(eligible_observations),
                    0
                ) AS benchmark_delay_rate

            FROM airport_performance

            GROUP BY airport_role

        ),

        comparisons AS (

            SELECT

                a.airport_role,
                a.airport_code,
                a.airport_city,
                a.eligible_observations,
                a.airport_delay_rate,
                b.benchmark_delay_rate,

                a.airport_delay_rate
                    - b.benchmark_delay_rate
                    AS difference_pp

            FROM airport_performance a

            INNER JOIN benchmarks b

                ON a.airport_role = b.airport_role

            WHERE a.eligible_observations
                      >= {MINIMUM_SUPPORT}

        ),

        ranked_airports AS (

            SELECT *,

                ROW_NUMBER() OVER (

                    PARTITION BY airport_role

                    ORDER BY difference_pp DESC,
                             airport_code

                ) AS delay_risk_rank

            FROM comparisons

        )

        SELECT

            airport_role,
            delay_risk_rank,
            airport_code,
            airport_city,
            eligible_observations,

            ROUND(airport_delay_rate, 2)
                AS airport_delay_rate,

            ROUND(benchmark_delay_rate, 2)
                AS benchmark_delay_rate,

            ROUND(difference_pp, 2)
                AS difference_pp

        FROM ranked_airports

        WHERE delay_risk_rank <= 10

        ORDER BY airport_role,
                 delay_risk_rank

    """).show(20, truncate=False)


    # ==========================================
    # 11. MINIMUM SAMPLE SUPPORT COVERAGE
    # ==========================================

    print("\n===== AIRPORT SAMPLE SUPPORT COVERAGE =====")

    spark.sql(f"""

        SELECT

            airport_role,

            COUNT(*) AS total_airports,

            COUNT_IF(

                eligible_observations
                    >= {MINIMUM_SUPPORT}

            ) AS supported_airports,

            COUNT_IF(

                eligible_observations
                    < {MINIMUM_SUPPORT}

            ) AS limited_sample_airports,

            SUM(eligible_observations)
                AS total_eligible_flights,

            SUM(

                CASE

                    WHEN eligible_observations
                        >= {MINIMUM_SUPPORT}

                    THEN eligible_observations

                    ELSE 0

                END

            ) AS supported_flights,

            ROUND(

                SUM(

                    CASE

                        WHEN eligible_observations
                            >= {MINIMUM_SUPPORT}

                        THEN eligible_observations

                        ELSE 0

                    END

                ) * 100.0

                / NULLIF(
                    SUM(eligible_observations),
                    0
                ),

                4

            ) AS coverage_percentage

        FROM airport_performance

        GROUP BY airport_role

        ORDER BY airport_role

    """).show(truncate=False)


    # Silent internal validation

    validation = spark.sql("""

        SELECT

            airport_role,

            COUNT(*) AS total_airports,

            SUM(total_flights) AS total_flights,

            SUM(cancelled_flights) AS cancelled_flights,

            SUM(diverted_flights) AS diverted_flights,

            SUM(eligible_arrivals) AS eligible_arrivals

        FROM airport_performance

        GROUP BY airport_role

    """).collect()

    assert len(validation) == 2

    for row in validation:

        assert row["total_airports"] == 357

        assert row["total_flights"] == 500000

        assert row["cancelled_flights"] == 8884

        assert row["diverted_flights"] == 1480

        assert row["eligible_arrivals"] == 489636


finally:

    spark.catalog.clearCache()

    spark.stop()
