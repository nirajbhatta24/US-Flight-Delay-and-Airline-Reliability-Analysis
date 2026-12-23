
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - Route Reliability"
)

MINIMUM_SUPPORT = 50


try:

    register_processed_view(spark)


    # ==========================================
    # 1. ROUTE PERFORMANCE AGGREGATION
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW route_metrics AS

        SELECT

            route_id,
            origin,
            dest,

            COUNT(*) AS total_flights,

            COUNT(DISTINCT airline_code)
                AS operating_airlines,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_arrivals,

            COUNT_IF(arrival_delayed_flag = 1)
                AS delayed_arrivals,

            COUNT_IF(arrival_on_time_flag = 1)
                AS on_time_arrivals,

            COUNT_IF(cancelled = 1)
                AS cancelled_flights,

            COUNT_IF(diverted = 1)
                AS diverted_flights,

            COUNT_IF(extreme_arrival_delay_flag = 1)
                AS extreme_delays,

            AVG(distance)
                AS mean_distance,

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

            AVG(arrival_delayed_flag) * 100
                AS arrival_delay_rate,

            AVG(arrival_on_time_flag) * 100
                AS on_time_rate,

            AVG(cancelled) * 100
                AS cancellation_rate,

            AVG(diverted) * 100
                AS diversion_rate,

            AVG(extreme_arrival_delay_flag) * 100
                AS extreme_delay_rate,

            SUM(positive_arrival_delay_minutes)
                AS total_positive_delay,

            AVG(positive_arrival_delay_minutes)
                AS positive_delay_per_flight,

            COUNT(recovered_to_on_time_flag)
                AS eligible_delayed_departures,

            COUNT_IF(recovered_to_on_time_flag = 1)
                AS recovered_flights,

            AVG(recovered_to_on_time_flag) * 100
                AS recovery_rate,

            AVG(delay_recovery_minutes)
                AS mean_recovery_minutes

        FROM flights_analytical

        GROUP BY route_id, origin, dest

    """)

    spark.catalog.cacheTable("route_metrics")


    # ==========================================
    # 2. ROUTE NETWORK COVERAGE
    # ==========================================

    print("\n===== ROUTE NETWORK COVERAGE =====")

    spark.sql("""

        SELECT

            COUNT(*) AS unique_routes,

            SUM(total_flights)
                AS total_flights,

            MIN(total_flights)
                AS minimum_route_volume,

            ROUND(AVG(total_flights), 2)
                AS mean_route_volume,

            PERCENTILE_APPROX(
                total_flights, 0.25, 10000
            ) AS p25_route_volume,

            PERCENTILE_APPROX(
                total_flights, 0.50, 10000
            ) AS median_route_volume,

            PERCENTILE_APPROX(
                total_flights, 0.75, 10000
            ) AS p75_route_volume,

            MAX(total_flights)
                AS maximum_route_volume

        FROM route_metrics

    """).show(vertical=True, truncate=False)


    # ==========================================
    # 3. BUSIEST FLIGHT ROUTES
    # ==========================================

    print("\n===== TOP 20 BUSIEST FLIGHT ROUTES =====")

    spark.sql("""

        SELECT

            route_id,

            total_flights,

            eligible_arrivals,

            operating_airlines,

            ROUND(mean_distance, 2)
                AS distance_miles,

            ROUND(arrival_delay_rate, 2)
                AS arrival_delay_rate,

            ROUND(cancellation_rate, 2)
                AS cancellation_rate,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay

        FROM route_metrics

        ORDER BY total_flights DESC,
                 route_id

        LIMIT 20

    """).show(20, truncate=False)


    # ==========================================
    # 4. HIGHEST AND LOWEST DELAY ROUTES
    # ==========================================

    for direction, description in [
        ("DESC", "HIGHEST"),
        ("ASC", "LOWEST")
    ]:

        print(
            f"\n===== {description} ROUTE DELAY RATES ====="
        )

        spark.sql(f"""

            SELECT

                route_id,

                total_flights,

                eligible_arrivals,

                delayed_arrivals,

                ROUND(arrival_delay_rate, 2)
                    AS arrival_delay_rate,

                ROUND(on_time_rate, 2)
                    AS on_time_rate,

                ROUND(mean_arrival_delay, 2)
                    AS mean_arrival_delay,

                ROUND(extreme_delay_rate, 2)
                    AS extreme_delay_rate

            FROM route_metrics

            WHERE eligible_arrivals
                >= {MINIMUM_SUPPORT}

            ORDER BY arrival_delay_rate {direction},
                     eligible_arrivals DESC,
                     route_id

            LIMIT 15

        """).show(15, truncate=False)


    # ==========================================
    # 5. ROUTE DISRUPTION PERFORMANCE
    # ==========================================

    print("\n===== HIGHEST ROUTE DISRUPTION RATES =====")

    spark.sql(f"""

        SELECT

            route_id,

            total_flights,

            cancelled_flights,

            diverted_flights,

            ROUND(cancellation_rate, 2)
                AS cancellation_rate,

            ROUND(diversion_rate, 2)
                AS diversion_rate,

            ROUND(

                (cancelled_flights + diverted_flights)
                * 100.0 / total_flights,

                2

            ) AS disruption_rate

        FROM route_metrics

        WHERE total_flights >= {MINIMUM_SUPPORT}

        ORDER BY

            (cancelled_flights + diverted_flights)
                * 100.0 / total_flights DESC,

            total_flights DESC,
            route_id

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 6. EXTREME DELAYS BY ROUTE
    # ==========================================

    print("\n===== HIGHEST ROUTE EXTREME DELAY RATES =====")

    spark.sql(f"""

        SELECT

            route_id,

            eligible_arrivals,

            extreme_delays,

            ROUND(extreme_delay_rate, 2)
                AS extreme_delay_rate,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay,

            ROUND(positive_delay_per_flight, 2)
                AS positive_delay_per_flight

        FROM route_metrics

        WHERE eligible_arrivals
            >= {MINIMUM_SUPPORT}

        ORDER BY extreme_delay_rate DESC,
                 eligible_arrivals DESC,
                 route_id

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 7. ROUTE DELAY BURDEN
    # ==========================================

    print("\n===== HIGHEST ROUTE DELAY BURDEN =====")

    spark.sql("""

        SELECT

            route_id,

            eligible_arrivals,

            total_positive_delay,

            ROUND(
                total_positive_delay / 60.0,
                2
            ) AS total_delay_hours,

            ROUND(positive_delay_per_flight, 2)
                AS positive_delay_per_flight,

            ROUND(arrival_delay_rate, 2)
                AS arrival_delay_rate

        FROM route_metrics

        ORDER BY total_positive_delay DESC,
                 route_id

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 8. ROUTE OPERATIONAL RECOVERY
    # ==========================================

    print("\n===== HIGHEST ROUTE RECOVERY RATES =====")

    spark.sql(f"""

        SELECT

            route_id,

            eligible_arrivals,

            eligible_delayed_departures,

            recovered_flights,

            eligible_delayed_departures
                - recovered_flights
                AS remained_delayed,

            ROUND(recovery_rate, 2)
                AS recovery_rate,

            ROUND(mean_recovery_minutes, 2)
                AS mean_recovery_minutes

        FROM route_metrics

        WHERE eligible_arrivals
            >= {MINIMUM_SUPPORT}

          AND eligible_delayed_departures >= 20

        ORDER BY recovery_rate DESC,
                 eligible_delayed_departures DESC,
                 route_id

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 9. DIRECTIONAL ROUTE COMPARISON
    # ==========================================

    print("\n===== DIRECTIONAL ROUTE RELIABILITY DIFFERENCES =====")

    spark.sql(f"""

        SELECT

            a.route_id AS forward_route,

            b.route_id AS reverse_route,

            a.eligible_arrivals AS forward_flights,

            b.eligible_arrivals AS reverse_flights,

            ROUND(a.arrival_delay_rate, 2)
                AS forward_delay_rate,

            ROUND(b.arrival_delay_rate, 2)
                AS reverse_delay_rate,

            ROUND(

                ABS(
                    a.arrival_delay_rate
                    - b.arrival_delay_rate
                ),

                2

            ) AS absolute_difference_pp,

            CASE

                WHEN a.arrival_delay_rate
                     > b.arrival_delay_rate

                    THEN a.route_id

                WHEN b.arrival_delay_rate
                     > a.arrival_delay_rate

                    THEN b.route_id

                ELSE 'Equal'

            END AS higher_delay_route

        FROM route_metrics a

        INNER JOIN route_metrics b

            ON a.origin = b.dest

           AND a.dest = b.origin

        WHERE a.origin < a.dest

          AND a.eligible_arrivals
              >= {MINIMUM_SUPPORT}

          AND b.eligible_arrivals
              >= {MINIMUM_SUPPORT}

        ORDER BY

            ABS(
                a.arrival_delay_rate
                - b.arrival_delay_rate
            ) DESC,

            a.route_id

        LIMIT 20

    """).show(20, truncate=False)


    # ==========================================
    # 10. SAMPLE SUPPORT SENSITIVITY ANALYSIS
    # ==========================================

    print("\n===== ROUTE SAMPLE SUPPORT SENSITIVITY =====")

    spark.sql("""

        WITH thresholds AS (

            SELECT EXPLODE(

                ARRAY(10, 30, 50, 100, 200, 500)

            ) AS minimum_flights

        )

        SELECT

            t.minimum_flights,

            COUNT_IF(

                r.eligible_arrivals
                    >= t.minimum_flights

            ) AS supported_routes,

            COUNT_IF(

                r.eligible_arrivals
                    < t.minimum_flights

            ) AS excluded_from_ranking,

            SUM(

                CASE

                    WHEN r.eligible_arrivals
                        >= t.minimum_flights

                    THEN r.eligible_arrivals

                    ELSE 0

                END

            ) AS supported_flights,

            ROUND(

                SUM(

                    CASE

                        WHEN r.eligible_arrivals
                            >= t.minimum_flights

                        THEN r.eligible_arrivals

                        ELSE 0

                    END

                ) * 100.0

                / SUM(r.eligible_arrivals),

                4

            ) AS coverage_percentage

        FROM route_metrics r

        CROSS JOIN thresholds t

        GROUP BY t.minimum_flights

        ORDER BY t.minimum_flights

    """).show(truncate=False)


    # Silent internal validation

    validation = spark.sql("""

        SELECT

            COUNT(*) AS unique_routes,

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

            SUM(extreme_delays)
                AS extreme_delays,

            SUM(total_positive_delay)
                AS total_positive_delay

        FROM route_metrics

    """).first()

    assert validation["unique_routes"] == 6840
    assert validation["total_flights"] == 500000
    assert validation["eligible_arrivals"] == 489636
    assert validation["delayed_arrivals"] == 111704
    assert validation["cancelled_flights"] == 8884
    assert validation["diverted_flights"] == 1480
    assert validation["extreme_delays"] == 16828
    assert validation["total_positive_delay"] == 8687668


finally:

    spark.catalog.clearCache()

    spark.stop()
