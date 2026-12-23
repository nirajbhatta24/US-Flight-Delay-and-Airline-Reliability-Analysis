
from flight_common import create_spark
from flight_storage import register_processed_view


spark = create_spark(
    "US Flight Analysis - State Geographical Analysis"
)

MINIMUM_SUPPORT = 500


try:

    register_processed_view(spark)


    # ==========================================
    # 1. GEOGRAPHICAL ENDPOINT TRANSFORMATION
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW state_endpoints AS

        SELECT

            state_role,
            state_code,
            airport_code,
            connected_state,

            airline_code,
            distance,
            cancelled,
            diverted,
            cancellation_code,
            dep_delay,
            dep_del15,
            arr_delay,
            arrival_eligible_flag,
            arrival_delayed_flag,
            arrival_on_time_flag,
            extreme_arrival_delay_flag,
            positive_arrival_delay_minutes,
            delay_recovery_minutes,
            recovered_to_on_time_flag

        FROM flights_analytical

        LATERAL VIEW STACK(

            2,

            'Origin',
            origin_state,
            origin,
            dest_state,

            'Destination',
            dest_state,
            dest,
            origin_state

        ) geography AS

            state_role,
            state_code,
            airport_code,
            connected_state

    """)


    # ==========================================
    # 2. STATE-LEVEL PERFORMANCE AGGREGATION
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW state_metrics AS

        SELECT

            state_role,
            state_code,

            COUNT(*) AS total_flights,

            COUNT(DISTINCT airport_code)
                AS unique_airports,

            COUNT(DISTINCT connected_state)
                AS connected_state_codes,

            COUNT(DISTINCT airline_code)
                AS operating_airlines,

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

            COUNT_IF(cancelled = 1)
                AS cancelled_flights,

            COUNT_IF(diverted = 1)
                AS diverted_flights,

            COUNT_IF(
                cancelled = 1
                AND cancellation_code = 'B'
            ) AS weather_cancellations,

            COUNT_IF(extreme_arrival_delay_flag = 1)
                AS extreme_delays,

            AVG(
                CASE
                    WHEN arrival_eligible_flag = 1
                    THEN dep_del15
                END
            ) * 100 AS departure_delay_rate,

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

            AVG(distance)
                AS mean_distance,

            SUM(positive_arrival_delay_minutes)
                AS total_positive_delay,

            AVG(positive_arrival_delay_minutes)
                AS positive_delay_per_flight,

            AVG(delay_recovery_minutes)
                AS mean_recovery_minutes,

            COUNT(recovered_to_on_time_flag)
                AS eligible_delayed_departures,

            COUNT_IF(recovered_to_on_time_flag = 1)
                AS recovered_flights,

            AVG(recovered_to_on_time_flag) * 100
                AS recovery_rate

        FROM state_endpoints

        GROUP BY state_role, state_code

    """)

    spark.catalog.cacheTable("state_metrics")


    # ==========================================
    # 3. GEOGRAPHICAL COVERAGE
    # ==========================================

    print("\n===== STATE GEOGRAPHICAL COVERAGE =====")

    spark.sql("""

        SELECT

            state_role,

            COUNT(*) AS unique_state_codes,

            SUM(total_flights)
                AS total_flights,

            SUM(eligible_arrivals)
                AS eligible_arrivals,

            SUM(unique_airports)
                AS airports,

            COUNT_IF(eligible_arrivals >= 500)
                AS supported_state_codes

        FROM state_metrics

        GROUP BY state_role

        ORDER BY state_role

    """).show(truncate=False)


    # ==========================================
    # 4. FLIGHT DISTRIBUTION BY STATE
    # ==========================================

    for role in ["Origin", "Destination"]:

        print(
            f"\n===== TOP 15 {role.upper()} STATES "
            "BY FLIGHT VOLUME ====="
        )

        spark.sql(f"""

            SELECT

                state_code,

                total_flights,

                unique_airports,

                connected_state_codes,

                operating_airlines,

                ROUND(
                    total_flights * 100.0 / 500000,
                    2
                ) AS sample_flight_share

            FROM state_metrics

            WHERE state_role = '{role}'

            ORDER BY total_flights DESC,
                     state_code

            LIMIT 15

        """).show(15, truncate=False)


    # ==========================================
    # 5. STATE-LEVEL RELIABILITY RANKINGS
    # ==========================================

    for role, metric, support, mean_delay in [

        (
            "Origin",
            "departure_delay_rate",
            "eligible_departures",
            "mean_departure_delay"
        ),

        (
            "Destination",
            "arrival_delay_rate",
            "eligible_arrivals",
            "mean_arrival_delay"
        )

    ]:

        for direction, description in [

            ("DESC", "HIGHEST"),
            ("ASC", "LOWEST")

        ]:

            print(
                f"\n===== {description} DELAY RATES "
                f"- {role.upper()} STATES ====="
            )

            spark.sql(f"""

                SELECT

                    state_code,

                    total_flights,

                    {support} AS eligible_flights,

                    ROUND({metric}, 2)
                        AS delay_rate,

                    ROUND(100 - {metric}, 2)
                        AS on_time_rate,

                    ROUND({mean_delay}, 2)
                        AS mean_delay,

                    ROUND(cancellation_rate, 2)
                        AS cancellation_rate

                FROM state_metrics

                WHERE state_role = '{role}'

                  AND {support} >= {MINIMUM_SUPPORT}

                ORDER BY {metric} {direction},
                         state_code

                LIMIT 15

            """).show(15, truncate=False)


    # ==========================================
    # 6. STATE-LEVEL FLIGHT DISRUPTIONS
    # ==========================================

    for role in ["Origin", "Destination"]:

        print(
            f"\n===== FLIGHT DISRUPTIONS "
            f"- {role.upper()} STATES ====="
        )

        spark.sql(f"""

            SELECT

                state_code,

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

            FROM state_metrics

            WHERE state_role = '{role}'

              AND total_flights >= {MINIMUM_SUPPORT}

            ORDER BY

                (cancelled_flights + diverted_flights)
                    * 100.0 / total_flights DESC,

                state_code

            LIMIT 15

        """).show(15, truncate=False)


    # ==========================================
    # 7. STATE-LEVEL EXTREME DELAYS
    # ==========================================

    print("\n===== EXTREME DELAYS BY DESTINATION STATE =====")

    spark.sql(f"""

        SELECT

            state_code,

            eligible_arrivals,

            extreme_delays,

            ROUND(extreme_delay_rate, 2)
                AS extreme_delay_rate,

            ROUND(mean_arrival_delay, 2)
                AS mean_arrival_delay,

            ROUND(positive_delay_per_flight, 2)
                AS positive_delay_per_flight

        FROM state_metrics

        WHERE state_role = 'Destination'

          AND eligible_arrivals >= {MINIMUM_SUPPORT}

        ORDER BY extreme_delay_rate DESC,
                 state_code

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 8. STATE-LEVEL DELAY BURDEN
    # ==========================================

    print("\n===== ARRIVAL DELAY BURDEN BY STATE =====")

    spark.sql("""

        WITH overall_burden AS (

            SELECT

                SUM(total_positive_delay)
                    AS overall_delay_minutes

            FROM state_metrics

            WHERE state_role = 'Destination'

        )

        SELECT

            s.state_code,

            s.eligible_arrivals,

            s.total_positive_delay,

            ROUND(
                s.total_positive_delay / 60.0,
                2
            ) AS total_delay_hours,

            ROUND(s.positive_delay_per_flight, 2)
                AS delay_minutes_per_flight,

            ROUND(

                s.total_positive_delay * 100.0
                / NULLIF(b.overall_delay_minutes, 0),

                2

            ) AS delay_burden_share

        FROM state_metrics s

        CROSS JOIN overall_burden b

        WHERE s.state_role = 'Destination'

        ORDER BY s.total_positive_delay DESC,
                 s.state_code

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 9. WEATHER-RELATED CANCELLATIONS
    # ==========================================

    for role in ["Origin", "Destination"]:

        print(
            f"\n===== WEATHER CANCELLATIONS "
            f"- {role.upper()} STATES ====="
        )

        spark.sql(f"""

            SELECT

                state_code,

                total_flights,

                cancelled_flights,

                weather_cancellations,

                ROUND(

                    weather_cancellations * 100.0
                    / NULLIF(cancelled_flights, 0),

                    2

                ) AS weather_share_of_cancellations,

                ROUND(

                    weather_cancellations * 100.0
                    / total_flights,

                    2

                ) AS weather_cancellation_rate

            FROM state_metrics

            WHERE state_role = '{role}'

            ORDER BY weather_cancellations DESC,
                     state_code

            LIMIT 15

        """).show(15, truncate=False)


    # ==========================================
    # 10. OPERATIONAL RECOVERY BY STATE
    # ==========================================

    print("\n===== OPERATIONAL RECOVERY BY ORIGIN STATE =====")

    spark.sql(f"""

        SELECT

            state_code,

            eligible_arrivals,

            eligible_delayed_departures,

            recovered_flights,

            eligible_delayed_departures
                - recovered_flights
                AS remained_delayed,

            ROUND(mean_recovery_minutes, 2)
                AS mean_recovery_minutes,

            ROUND(recovery_rate, 2)
                AS recovery_rate

        FROM state_metrics

        WHERE state_role = 'Origin'

          AND eligible_arrivals >= {MINIMUM_SUPPORT}

          AND eligible_delayed_departures >= 100

        ORDER BY recovery_rate DESC,
                 state_code

        LIMIT 15

    """).show(15, truncate=False)


    # ==========================================
    # 11. GEOGRAPHICAL SCOPE COMPARISON
    # ==========================================

    print("\n===== GEOGRAPHICAL SCOPE COMPARISON =====")

    spark.sql("""

        WITH geographical_scope AS (

            SELECT *,

                CASE

                    WHEN origin_state = dest_state

                        THEN 'Within Same State Code'

                    ELSE 'Between Different State Codes'

                END AS geographical_scope

            FROM flights_analytical

        )

        SELECT

            geographical_scope,

            COUNT(*) AS total_flights,

            COUNT_IF(arrival_eligible_flag = 1)
                AS eligible_completed,

            ROUND(AVG(distance), 2)
                AS mean_distance,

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
                AS mean_arrival_delay,

            ROUND(
                AVG(delay_recovery_minutes),
                2
            ) AS mean_recovery_minutes,

            ROUND(
                AVG(recovered_to_on_time_flag) * 100,
                2
            ) AS recovery_rate

        FROM geographical_scope

        GROUP BY geographical_scope

        ORDER BY total_flights

    """).show(truncate=False)


    # ==========================================
    # 12. STATE-LEVEL SAMPLE SUPPORT
    # ==========================================

    print("\n===== STATE SAMPLE SUPPORT COVERAGE =====")

    spark.sql("""

        WITH thresholds AS (

            SELECT EXPLODE(

                ARRAY(100, 500, 1000, 5000)

            ) AS minimum_flights

        )

        SELECT

            s.state_role,

            t.minimum_flights,

            COUNT(*) AS total_state_codes,

            COUNT_IF(
                s.eligible_arrivals >= t.minimum_flights
            ) AS supported_state_codes,

            SUM(

                CASE

                    WHEN s.eligible_arrivals
                         >= t.minimum_flights

                    THEN s.eligible_arrivals

                    ELSE 0

                END

            ) AS supported_flights,

            ROUND(

                SUM(

                    CASE

                        WHEN s.eligible_arrivals
                             >= t.minimum_flights

                        THEN s.eligible_arrivals

                        ELSE 0

                    END

                ) * 100.0

                / SUM(s.eligible_arrivals),

                4

            ) AS coverage_percentage

        FROM state_metrics s

        CROSS JOIN thresholds t

        GROUP BY

            s.state_role,
            t.minimum_flights

        ORDER BY

            s.state_role,
            t.minimum_flights

    """).show(8, truncate=False)


    # ==========================================
    # 13. MASTER STATE GEOGRAPHICAL VIEW
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW state_geography_master AS

        SELECT

            COALESCE(o.state_code, d.state_code)
                AS state_code,

            o.total_flights
                AS origin_total_flights,

            d.total_flights
                AS destination_total_flights,

            o.unique_airports
                AS origin_airports,

            d.unique_airports
                AS destination_airports,

            o.eligible_departures
                AS eligible_departures,

            d.eligible_arrivals
                AS eligible_arrivals,

            o.departure_delay_rate
                AS origin_departure_delay_rate,

            d.arrival_delay_rate
                AS destination_arrival_delay_rate,

            d.on_time_rate
                AS destination_on_time_rate,

            o.cancellation_rate
                AS origin_cancellation_rate,

            d.cancellation_rate
                AS destination_cancellation_rate,

            o.diversion_rate
                AS origin_diversion_rate,

            d.diversion_rate
                AS destination_diversion_rate,

            d.extreme_delay_rate
                AS destination_extreme_delay_rate,

            o.weather_cancellations
                AS origin_weather_cancellations,

            d.weather_cancellations
                AS destination_weather_cancellations,

            d.total_positive_delay
                AS destination_delay_burden,

            d.positive_delay_per_flight
                AS destination_delay_per_flight,

            o.recovery_rate
                AS origin_recovery_rate,

            d.recovery_rate
                AS destination_recovery_rate

        FROM (

            SELECT *

            FROM state_metrics

            WHERE state_role = 'Origin'

        ) o

        FULL OUTER JOIN (

            SELECT *

            FROM state_metrics

            WHERE state_role = 'Destination'

        ) d

            ON o.state_code = d.state_code

    """)


    print("\n===== MASTER STATE GEOGRAPHICAL DATASET =====")

    spark.sql("""

        SELECT

            state_code,

            origin_total_flights,

            destination_total_flights,

            ROUND(origin_departure_delay_rate, 2)
                AS origin_departure_delay_rate,

            ROUND(destination_arrival_delay_rate, 2)
                AS destination_arrival_delay_rate,

            ROUND(origin_cancellation_rate, 2)
                AS origin_cancellation_rate,

            ROUND(destination_cancellation_rate, 2)
                AS destination_cancellation_rate,

            destination_delay_burden

        FROM state_geography_master

        ORDER BY

            origin_total_flights DESC NULLS LAST,

            state_code

    """).show(20, truncate=False)


    # Silent internal validation

    validation = spark.sql("""

        SELECT

            state_role,

            COUNT(*) AS state_codes,

            SUM(total_flights) AS total_flights,

            SUM(eligible_arrivals) AS eligible_arrivals,

            SUM(delayed_arrivals) AS delayed_arrivals,

            SUM(cancelled_flights) AS cancelled_flights,

            SUM(diverted_flights) AS diverted_flights,

            SUM(weather_cancellations)
                AS weather_cancellations,

            SUM(total_positive_delay)
                AS total_positive_delay

        FROM state_metrics

        GROUP BY state_role

    """).collect()

    assert len(validation) == 2

    for row in validation:

        assert row["state_codes"] == 52
        assert row["total_flights"] == 500000
        assert row["eligible_arrivals"] == 489636
        assert row["delayed_arrivals"] == 111704
        assert row["cancelled_flights"] == 8884
        assert row["diverted_flights"] == 1480
        assert row["weather_cancellations"] == 5720
        assert row["total_positive_delay"] == 8687668

    assert spark.table(
        "state_geography_master"
    ).count() == 52


finally:

    spark.catalog.clearCache()

    spark.stop()
