
from flight_common import (
    create_spark,
    register_raw_view
)


spark = create_spark(
    "US Flight Analysis - Data Consistency"
)


try:

    register_raw_view(spark)

    spark.catalog.cacheTable("flights_raw")


    # ==========================================
    # 1. VALIDATION RULES
    # ==========================================

    # Structure:
    # Rule name, eligibility condition,
    # violation condition

    rules = [

        # Temporal consistency

        (
            "Flight date range",
            "flight_date IS NOT NULL",
            """
            flight_date NOT BETWEEN
                DATE '2025-01-01'
                AND DATE '2026-08-31'
            """
        ),

        (
            "Year consistency",
            "flight_date IS NOT NULL",
            "NOT (year <=> YEAR(flight_date))"
        ),

        (
            "Month consistency",
            "flight_date IS NOT NULL",
            "NOT (month <=> MONTH(flight_date))"
        ),

        (
            "Weekday consistency",
            "flight_date IS NOT NULL",
            """
            NOT (
                day_of_week <=>
                (WEEKDAY(flight_date) + 1)
            )
            """
        ),


        # Flight status consistency

        (
            "Cancellation indicator",
            "TRUE",
            "cancelled IS NULL OR cancelled NOT IN (0, 1)"
        ),

        (
            "Diversion indicator",
            "TRUE",
            "diverted IS NULL OR diverted NOT IN (0, 1)"
        ),

        (
            "Conflicting flight status",
            "TRUE",
            "cancelled = 1 AND diverted = 1"
        ),


        # Delay indicator consistency

        (
            "Departure delay indicator domain",
            "dep_del15 IS NOT NULL",
            "dep_del15 NOT IN (0, 1)"
        ),

        (
            "Arrival delay indicator domain",
            "arr_del15 IS NOT NULL",
            "arr_del15 NOT IN (0, 1)"
        ),

        (
            "Departure delay classification",
            "dep_delay IS NOT NULL",
            """
            NOT (
                dep_del15 <=>
                CASE WHEN dep_delay >= 15
                     THEN 1 ELSE 0 END
            )
            """
        ),

        (
            "Arrival delay classification",
            "arr_delay IS NOT NULL",
            """
            NOT (
                arr_del15 <=>
                CASE WHEN arr_delay >= 15
                     THEN 1 ELSE 0 END
            )
            """
        ),


        # Numerical validity

        (
            "Positive flight distance",
            "distance IS NOT NULL",
            "distance <= 0"
        ),

        (
            "Positive scheduled duration",
            "sched_elapsed_time IS NOT NULL",
            "sched_elapsed_time <= 0"
        ),

        (
            "Positive actual duration",
            "actual_elapsed_time IS NOT NULL",
            "actual_elapsed_time <= 0"
        ),

        (
            "Positive air time",
            "air_time IS NOT NULL",
            "air_time <= 0"
        ),

        (
            "Non-negative taxi-out time",
            "taxi_out IS NOT NULL",
            "taxi_out < 0"
        ),

        (
            "Non-negative taxi-in time",
            "taxi_in IS NOT NULL",
            "taxi_in < 0"
        )

    ]


    # ==========================================
    # 2. HHMM TIME FORMAT VALIDATION
    # ==========================================

    time_columns = [

        "sched_dep_time",
        "dep_time",
        "wheels_off",
        "wheels_on",
        "sched_arr_time",
        "arr_time"

    ]

    for column in time_columns:

        rules.append((

            f"HHMM validity: {column}",

            f"{column} IS NOT NULL",

            f"""
            NOT (

                {column} = 2400

                OR (

                    {column} BETWEEN 0 AND 2359

                    AND PMOD({column}, 100) < 60

                )
            )
            """
        ))


    # ==========================================
    # 3. OPERATIONAL ARITHMETIC RULES
    # ==========================================

    completed = """
        cancelled = 0
        AND diverted = 0
    """

    cause_columns = [

        "carrier_delay",
        "weather_delay",
        "nas_delay",
        "security_delay",
        "late_aircraft_delay"

    ]

    causes_available = " AND ".join(

        f"{column} IS NOT NULL"

        for column in cause_columns

    )

    negative_causes = " OR ".join(

        f"{column} < 0"

        for column in cause_columns

    )

    cause_total = " + ".join(cause_columns)


    rules.extend([

        (
            "Actual duration components",

            f"""
            {completed}
            AND actual_elapsed_time IS NOT NULL
            AND taxi_out IS NOT NULL
            AND air_time IS NOT NULL
            AND taxi_in IS NOT NULL
            """,

            """
            actual_elapsed_time <>
                taxi_out + air_time + taxi_in
            """
        ),

        (
            "Arrival delay arithmetic",

            f"""
            {completed}
            AND arr_delay IS NOT NULL
            AND dep_delay IS NOT NULL
            AND actual_elapsed_time IS NOT NULL
            AND sched_elapsed_time > 0
            """,

            """
            arr_delay <> (

                dep_delay
                + actual_elapsed_time
                - sched_elapsed_time

            )
            """
        ),

        (
            "Non-negative delay causes",

            causes_available,

            negative_causes
        ),

        (
            "Delay cause total consistency",

            f"""
            {completed}
            AND arr_del15 = 1
            AND arr_delay IS NOT NULL
            AND {causes_available}
            """,

            f"({cause_total}) <> arr_delay"
        )

    ])

    assert len(rules) == 27


    # ==========================================
    # 4. EXECUTE ALL VALIDATION RULES
    # ==========================================

    aggregate_expressions = []

    stack_expressions = []

    for index, (name, eligible, violation) in enumerate(rules):

        aggregate_expressions.extend([

            f"""
            COUNT_IF({eligible})
                AS checked_{index}
            """,

            f"""
            COUNT_IF(
                ({eligible})
                AND ({violation})
            ) AS failed_{index}
            """

        ])

        stack_expressions.append(

            f"""
            '{name}',
            checked_{index},
            failed_{index}
            """

        )

    aggregate_sql = ", ".join(
        aggregate_expressions
    )

    stack_sql = ", ".join(
        stack_expressions
    )


    validation_results = spark.sql(f"""

        WITH validation_counts AS (

            SELECT

                {aggregate_sql}

            FROM flights_raw

        ),

        rule_results AS (

            SELECT

                STACK(

                    {len(rules)},

                    {stack_sql}

                ) AS (

                    validation_rule,
                    checked_records,
                    violation_count

                )

            FROM validation_counts

        )

        SELECT

            validation_rule,
            checked_records,
            violation_count,

            ROUND(

                violation_count * 100.0 /
                NULLIF(checked_records, 0),

                4

            ) AS violation_percentage

        FROM rule_results

        ORDER BY violation_count DESC,
                 validation_rule

    """)

    validation_results.createOrReplaceTempView(
        "validation_results"
    )

    spark.catalog.cacheTable(
        "validation_results"
    )

    print("\n===== DATA CONSISTENCY VALIDATION =====")

    validation_results.show(
        27, truncate=False
    )


    # ==========================================
    # 5. DATA QUALITY ISSUES
    # ==========================================

    print("\n===== IDENTIFIED DATA QUALITY ISSUES =====")

    spark.sql("""

        SELECT *

        FROM validation_results

        WHERE violation_count > 0

        ORDER BY violation_count DESC

    """).show(truncate=False)


    # ==========================================
    # 6. INVALID SCHEDULED DURATION
    # ==========================================

    print("\n===== INVALID SCHEDULED DURATION =====")

    spark.sql("""

        SELECT

            flight_date,
            airline_code,
            flight_number,
            origin,
            dest,
            distance,
            sched_elapsed_time,
            cancelled,
            diverted

        FROM flights_raw

        WHERE sched_elapsed_time <= 0

    """).show(30, truncate=False)


    # ==========================================
    # 7. ARRIVAL DELAY ARITHMETIC MISMATCHES
    # ==========================================

    print("\n===== ARRIVAL DELAY ARITHMETIC MISMATCHES =====")

    spark.sql("""

        WITH calculated_delays AS (

            SELECT

                flight_date,
                airline_code,
                flight_number,
                origin,
                dest,

                dep_delay,
                arr_delay,

                sched_elapsed_time,
                actual_elapsed_time,

                arr_del15,

                dep_delay
                    + actual_elapsed_time
                    - sched_elapsed_time
                    AS calculated_arr_delay

            FROM flights_raw

            WHERE cancelled = 0
              AND diverted = 0
              AND sched_elapsed_time > 0
              AND arr_delay IS NOT NULL
              AND dep_delay IS NOT NULL
              AND actual_elapsed_time IS NOT NULL

        )

        SELECT

            *,

            arr_delay - calculated_arr_delay
                AS difference_minutes,

            CASE

                WHEN arr_del15 <>

                    CASE
                        WHEN calculated_arr_delay >= 15
                        THEN 1 ELSE 0
                    END

                THEN 'Yes'

                ELSE 'No'

            END AS classification_changes

        FROM calculated_delays

        WHERE arr_delay <> calculated_arr_delay

        ORDER BY ABS(
            arr_delay - calculated_arr_delay
        ) DESC

    """).show(50, truncate=False)


    # ==========================================
    # 8. DELAY CAUSE MISMATCHES
    # ==========================================

    print("\n===== DELAY CAUSE MISMATCHES =====")

    spark.sql(f"""

        WITH delay_attribution AS (

            SELECT

                flight_date,
                airline_code,
                flight_number,
                origin,
                dest,

                arr_delay,

                carrier_delay,
                weather_delay,
                nas_delay,
                security_delay,
                late_aircraft_delay,

                {cause_total}
                    AS attributed_delay

            FROM flights_raw

            WHERE cancelled = 0
              AND diverted = 0
              AND arr_del15 = 1
              AND arr_delay IS NOT NULL
              AND {causes_available}

        )

        SELECT

            *,

            arr_delay - attributed_delay
                AS unattributed_difference

        FROM delay_attribution

        WHERE arr_delay <> attributed_delay

        ORDER BY ABS(
            arr_delay - attributed_delay
        ) DESC

    """).show(50, truncate=False)


    # ==========================================
    # 9. RECORD-LEVEL QUALITY SUMMARY
    # ==========================================

    issue_conditions = [

        f"""
        CASE

            WHEN ({eligible})
             AND ({violation})

            THEN 1 ELSE 0

        END
        """

        for name, eligible, violation in rules

    ]

    issue_sql = " + ".join(issue_conditions)

    print("\n===== RECORD-LEVEL DATA QUALITY =====")

    spark.sql(f"""

        WITH assessed_records AS (

            SELECT

                ({issue_sql}) AS issue_count

            FROM flights_raw

        )

        SELECT

            issue_count,

            COUNT(*) AS flight_records,

            ROUND(

                COUNT(*) * 100.0 /
                SUM(COUNT(*)) OVER (),

                4

            ) AS percentage

        FROM assessed_records

        GROUP BY issue_count

        ORDER BY issue_count

    """).show(truncate=False)


finally:

    spark.catalog.clearCache()

    spark.stop()
