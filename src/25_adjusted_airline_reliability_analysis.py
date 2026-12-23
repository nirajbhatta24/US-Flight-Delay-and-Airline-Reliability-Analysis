
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Adjusted Airline Reliability"
)

MINIMUM_PEER_SUPPORT = 30
MINIMUM_COVERAGE = 50


try:

    register_processed_view(spark)


    # ==========================================
    # 1. AIRLINE PERFORMANCE WITHIN EACH STRATUM
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW airline_strata AS

        SELECT

            airline_code,
            route_id,
            season,
            departure_period,

            COUNT(*) AS airline_flights,

            SUM(arrival_delayed_flag)
                AS airline_delayed_flights

        FROM flights_analytical

        WHERE arrival_eligible_flag = 1

        GROUP BY

            airline_code,
            route_id,
            season,
            departure_period

    """)

    spark.catalog.cacheTable("airline_strata")


    # ==========================================
    # 2. OVERALL STRATUM PERFORMANCE
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW stratum_totals AS

        SELECT

            route_id,
            season,
            departure_period,

            SUM(airline_flights)
                AS stratum_flights,

            SUM(airline_delayed_flights)
                AS stratum_delayed_flights,

            COUNT(*) AS operating_airlines

        FROM airline_strata

        GROUP BY

            route_id,
            season,
            departure_period

    """)

    spark.catalog.cacheTable("stratum_totals")


    print("\n===== COMPARABLE OPERATING CONDITIONS =====")

    spark.sql("""

        SELECT

            COUNT(*) AS total_strata,

            COUNT_IF(operating_airlines = 1)
                AS single_airline_strata,

            COUNT_IF(operating_airlines >= 2)
                AS multiple_airline_strata,

            SUM(stratum_flights)
                AS total_eligible_flights,

            SUM(

                CASE

                    WHEN operating_airlines >= 2
                        THEN stratum_flights

                    ELSE 0

                END

            ) AS flights_in_multi_airline_strata

        FROM stratum_totals

    """).show(vertical=True, truncate=False)


    # ==========================================
    # 3. LEAVE-ONE-AIRLINE-OUT BENCHMARK
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW airline_peer_comparison AS

        WITH peer_counts AS (

            SELECT

                a.airline_code,
                a.route_id,
                a.season,
                a.departure_period,

                a.airline_flights,
                a.airline_delayed_flights,

                s.stratum_flights
                    - a.airline_flights
                    AS peer_flights,

                s.stratum_delayed_flights
                    - a.airline_delayed_flights
                    AS peer_delayed_flights,

                s.operating_airlines - 1
                    AS peer_airlines

            FROM airline_strata a

            INNER JOIN stratum_totals s

                ON a.route_id = s.route_id

               AND a.season = s.season

               AND a.departure_period =
                   s.departure_period

        )

        SELECT *,

            CAST(peer_delayed_flights AS DOUBLE)

                / NULLIF(peer_flights, 0)

                AS peer_delay_probability

        FROM peer_counts

    """)

    spark.catalog.cacheTable(
        "airline_peer_comparison"
    )


    # ==========================================
    # 4. EXAMPLE COMPARABLE STRATA
    # ==========================================

    print("\n===== EXAMPLE AIRLINE PEER COMPARISONS =====")

    spark.sql(f"""

        SELECT

            airline_code,
            route_id,
            season,
            departure_period,

            airline_flights,

            airline_delayed_flights,

            peer_flights,

            peer_airlines,

            ROUND(

                airline_delayed_flights
                * 100.0 / airline_flights,

                2

            ) AS observed_delay_rate,

            ROUND(

                peer_delay_probability * 100,

                2

            ) AS peer_delay_rate

        FROM airline_peer_comparison

        WHERE peer_flights >= {MINIMUM_PEER_SUPPORT}

        ORDER BY airline_flights DESC,
                 airline_code,
                 route_id,
                 season,
                 departure_period

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 5. THRESHOLD-BASED BENCHMARK AGGREGATION
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW adjusted_airline_metrics AS

        WITH thresholds AS (

            SELECT EXPLODE(

                ARRAY(10, 30, 50)

            ) AS minimum_peer_flights

        ),

        matched_metrics AS (

            SELECT

                p.airline_code,

                t.minimum_peer_flights,

                SUM(p.airline_flights)
                    AS total_eligible_flights,

                SUM(p.airline_delayed_flights)
                    AS total_delayed_flights,

                COUNT(*) AS total_strata,

                COUNT_IF(

                    p.peer_flights
                        >= t.minimum_peer_flights

                ) AS matched_strata,

                SUM(

                    CASE

                        WHEN p.peer_flights
                             >= t.minimum_peer_flights

                        THEN p.airline_flights

                        ELSE 0

                    END

                ) AS matched_flights,

                SUM(

                    CASE

                        WHEN p.peer_flights
                             >= t.minimum_peer_flights

                        THEN p.airline_delayed_flights

                        ELSE 0

                    END

                ) AS observed_matched_delays,

                SUM(

                    CASE

                        WHEN p.peer_flights
                             >= t.minimum_peer_flights

                        THEN p.airline_flights
                             * p.peer_delay_probability

                        ELSE 0.0

                    END

                ) AS expected_matched_delays

            FROM airline_peer_comparison p

            CROSS JOIN thresholds t

            GROUP BY

                p.airline_code,
                t.minimum_peer_flights

        )

        SELECT *,

            total_delayed_flights * 100.0

                / NULLIF(total_eligible_flights, 0)

                AS raw_delay_rate,

            matched_flights * 100.0

                / NULLIF(total_eligible_flights, 0)

                AS coverage_percentage,

            observed_matched_delays * 100.0

                / NULLIF(matched_flights, 0)

                AS matched_observed_rate,

            expected_matched_delays * 100.0

                / NULLIF(matched_flights, 0)

                AS expected_delay_rate,

            (

                observed_matched_delays
                - expected_matched_delays

            ) * 100.0

                / NULLIF(matched_flights, 0)

                AS adjusted_difference_pp

        FROM matched_metrics

    """)

    spark.catalog.cacheTable(
        "adjusted_airline_metrics"
    )


    # ==========================================
    # 6. ADJUSTED AIRLINE RELIABILITY
    # ==========================================

    print("\n===== ADJUSTED AIRLINE RELIABILITY =====")

    spark.sql(f"""

        SELECT

            airline_code,

            total_eligible_flights,

            matched_flights,

            matched_strata,

            ROUND(coverage_percentage, 2)
                AS coverage_percentage,

            ROUND(raw_delay_rate, 2)
                AS raw_delay_rate,

            ROUND(matched_observed_rate, 2)
                AS matched_observed_rate,

            ROUND(expected_delay_rate, 2)
                AS expected_delay_rate,

            ROUND(adjusted_difference_pp, 2)
                AS adjusted_difference_pp

        FROM adjusted_airline_metrics

        WHERE minimum_peer_flights =
            {MINIMUM_PEER_SUPPORT}

        ORDER BY adjusted_difference_pp ASC NULLS LAST,
                 airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 7. ADJUSTED PERFORMANCE CLASSIFICATION
    # ==========================================

    print("\n===== ADJUSTED PERFORMANCE CLASSIFICATION =====")

    spark.sql(f"""

        SELECT

            airline_code,

            observed_matched_delays,

            ROUND(expected_matched_delays, 2)
                AS expected_matched_delays,

            ROUND(

                observed_matched_delays
                - expected_matched_delays,

                2

            ) AS excess_delayed_flights,

            ROUND(adjusted_difference_pp, 2)
                AS adjusted_difference_pp,

            ROUND(coverage_percentage, 2)
                AS coverage_percentage,

            CASE

                WHEN matched_flights = 0
                    THEN 'No Comparable Flights'

                WHEN coverage_percentage < {MINIMUM_COVERAGE}
                    THEN 'Limited Coverage'

                WHEN adjusted_difference_pp < 0
                    THEN 'Better Than Peer Benchmark'

                WHEN adjusted_difference_pp > 0
                    THEN 'Worse Than Peer Benchmark'

                ELSE 'Equal to Peer Benchmark'

            END AS adjusted_performance

        FROM adjusted_airline_metrics

        WHERE minimum_peer_flights =
            {MINIMUM_PEER_SUPPORT}

        ORDER BY adjusted_difference_pp ASC NULLS LAST,
                 airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 8. RAW VS ADJUSTED AIRLINE RANKINGS
    # ==========================================

    print("\n===== RAW VS ADJUSTED AIRLINE RANKINGS =====")

    spark.sql(f"""

        WITH supported_airlines AS (

            SELECT *

            FROM adjusted_airline_metrics

            WHERE minimum_peer_flights =
                {MINIMUM_PEER_SUPPORT}

              AND coverage_percentage >=
                {MINIMUM_COVERAGE}

              AND matched_flights > 0

        ),

        rankings AS (

            SELECT *,

                DENSE_RANK() OVER (

                    ORDER BY raw_delay_rate ASC

                ) AS raw_rank,

                DENSE_RANK() OVER (

                    ORDER BY adjusted_difference_pp ASC

                ) AS adjusted_rank

            FROM supported_airlines

        )

        SELECT

            airline_code,

            raw_rank,

            adjusted_rank,

            raw_rank - adjusted_rank
                AS rank_improvement,

            ROUND(raw_delay_rate, 2)
                AS raw_delay_rate,

            ROUND(adjusted_difference_pp, 2)
                AS adjusted_difference_pp,

            ROUND(coverage_percentage, 2)
                AS coverage_percentage

        FROM rankings

        ORDER BY adjusted_rank,
                 airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 9. PEER SUPPORT SENSITIVITY ANALYSIS
    # ==========================================

    print("\n===== PEER SUPPORT SENSITIVITY ANALYSIS =====")

    spark.sql("""

        SELECT

            airline_code,

            ROUND(

                MAX(

                    CASE

                        WHEN minimum_peer_flights = 10
                        THEN adjusted_difference_pp

                    END

                ), 2

            ) AS adjusted_pp_10,

            ROUND(

                MAX(

                    CASE

                        WHEN minimum_peer_flights = 30
                        THEN adjusted_difference_pp

                    END

                ), 2

            ) AS adjusted_pp_30,

            ROUND(

                MAX(

                    CASE

                        WHEN minimum_peer_flights = 50
                        THEN adjusted_difference_pp

                    END

                ), 2

            ) AS adjusted_pp_50,

            ROUND(

                MAX(

                    CASE

                        WHEN minimum_peer_flights = 10
                        THEN coverage_percentage

                    END

                ), 2

            ) AS coverage_10,

            ROUND(

                MAX(

                    CASE

                        WHEN minimum_peer_flights = 30
                        THEN coverage_percentage

                    END

                ), 2

            ) AS coverage_30,

            ROUND(

                MAX(

                    CASE

                        WHEN minimum_peer_flights = 50
                        THEN coverage_percentage

                    END

                ), 2

            ) AS coverage_50

        FROM adjusted_airline_metrics

        GROUP BY airline_code

        ORDER BY airline_code

    """).show(14, truncate=False)


    # ==========================================
    # 10. OVERALL MATCHED FLIGHT COVERAGE
    # ==========================================

    print("\n===== OVERALL PEER MATCHING COVERAGE =====")

    spark.sql(f"""

        SELECT

            minimum_peer_flights,

            SUM(total_eligible_flights)
                AS total_eligible_flights,

            SUM(matched_flights)
                AS matched_flights,

            SUM(total_eligible_flights)
                - SUM(matched_flights)
                AS unmatched_flights,

            ROUND(

                SUM(matched_flights) * 100.0

                / SUM(total_eligible_flights),

                4

            ) AS overall_coverage_percentage,

            COUNT_IF(

                coverage_percentage
                    >= {MINIMUM_COVERAGE}

            ) AS supported_airlines

        FROM adjusted_airline_metrics

        GROUP BY minimum_peer_flights

        ORDER BY minimum_peer_flights

    """).show(truncate=False)


    # Silent internal validation

    totals = spark.sql("""

        SELECT

            SUM(airline_flights)
                AS total_flights,

            SUM(airline_delayed_flights)
                AS delayed_flights,

            COUNT_IF(peer_flights < 0)
                AS invalid_peer_counts,

            COUNT_IF(

                peer_delay_probability < 0

                OR peer_delay_probability > 1

            ) AS invalid_peer_probabilities

        FROM airline_peer_comparison

    """).first()

    assert totals["total_flights"] == 489636

    assert totals["delayed_flights"] == 111704

    assert totals["invalid_peer_counts"] == 0

    assert totals["invalid_peer_probabilities"] == 0

    invalid_matches = spark.sql("""

        SELECT COUNT(*) AS invalid_records

        FROM adjusted_airline_metrics

        WHERE matched_flights > total_eligible_flights

           OR observed_matched_delays > matched_flights

           OR expected_matched_delays < 0

           OR expected_matched_delays > matched_flights

    """).first()

    assert invalid_matches["invalid_records"] == 0


finally:

    spark.catalog.clearCache()

    spark.stop()
