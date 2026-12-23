
from flight_common import (
    create_spark,
    register_raw_view
)


spark = create_spark(
    "US Flight Analysis - Missing Value Analysis"
)


try:

    df = register_raw_view(spark)

    spark.catalog.cacheTable("flights_raw")


    # ==========================================
    # 1. MISSING VALUES ACROSS ALL ATTRIBUTES
    # ==========================================

    print("\n===== MISSING VALUE ANALYSIS =====")

    queries = []

    for column, data_type in df.dtypes:

        queries.append(f"""
            SELECT
                '{column}' AS attribute,
                '{data_type}' AS data_type,

                COUNT(*) AS total_records,

                COUNT(`{column}`) AS valid_records,

                COUNT(*) - COUNT(`{column}`)
                    AS missing_records,

                ROUND(
                    (COUNT(*) - COUNT(`{column}`))
                    * 100.0 / COUNT(*),
                    4
                ) AS missing_percentage

            FROM flights_raw
        """)

    missing_summary = spark.sql(
        " UNION ALL ".join(queries)
    )

    missing_summary.createOrReplaceTempView(
        "missing_summary"
    )

    spark.catalog.cacheTable("missing_summary")

    spark.sql("""
        SELECT *
        FROM missing_summary
        ORDER BY missing_records DESC, attribute
    """).show(40, truncate=False)


    # ==========================================
    # 2. ATTRIBUTES WITH MISSING VALUES
    # ==========================================

    print("\n===== ATTRIBUTES WITH MISSING VALUES =====")

    spark.sql("""
        SELECT
            attribute,
            missing_records,
            missing_percentage

        FROM missing_summary

        WHERE missing_records > 0

        ORDER BY missing_percentage DESC, attribute
    """).show(40, truncate=False)


    # ==========================================
    # 3. OVERALL DATA COMPLETENESS
    # ==========================================

    print("\n===== OVERALL DATA COMPLETENESS =====")

    spark.sql("""
        SELECT

            COUNT(*) AS total_attributes,

            SUM(
                CASE WHEN missing_records > 0
                    THEN 1 ELSE 0
                END
            ) AS attributes_with_missing_values,

            SUM(
                CASE WHEN missing_records = 0
                    THEN 1 ELSE 0
                END
            ) AS complete_attributes,

            SUM(total_records) AS total_data_cells,

            SUM(missing_records) AS missing_data_cells,

            ROUND(
                SUM(missing_records) * 100.0 /
                SUM(total_records),
                4
            ) AS overall_missing_percentage,

            ROUND(
                SUM(valid_records) * 100.0 /
                SUM(total_records),
                4
            ) AS data_completeness_percentage

        FROM missing_summary
    """).show(truncate=False)


    # ==========================================
    # 4. EMPTY STRING INVESTIGATION
    # ==========================================

    print("\n===== EMPTY STRING ANALYSIS =====")

    string_columns = [
        column
        for column, data_type in df.dtypes
        if data_type == "string"
    ]

    blank_queries = []

    for column in string_columns:

        blank_queries.append(f"""
            SELECT

                '{column}' AS attribute,

                SUM(
                    CASE
                        WHEN `{column}` IS NOT NULL
                         AND TRIM(`{column}`) = ''
                        THEN 1 ELSE 0
                    END
                ) AS blank_records

            FROM flights_raw
        """)

    spark.sql(
        " UNION ALL ".join(blank_queries)
    ).orderBy(
        "attribute"
    ).show(20, truncate=False)


    # ==========================================
    # 5. MISSING VALUES BY FLIGHT OUTCOME
    # ==========================================

    print("\n===== MISSING VALUES BY FLIGHT OUTCOME =====")

    spark.sql("""
        WITH flight_status AS (

            SELECT *,

                CASE
                    WHEN cancelled = 0 AND diverted = 0
                        THEN 'Completed'

                    WHEN cancelled = 1 AND diverted = 0
                        THEN 'Cancelled'

                    WHEN cancelled = 0 AND diverted = 1
                        THEN 'Diverted'

                    ELSE 'Unknown or Conflicting'
                END AS flight_outcome

            FROM flights_raw
        )

        SELECT

            flight_outcome,

            COUNT(*) AS total_flights,

            COUNT(*) - COUNT(dep_time)
                AS missing_dep_time,

            COUNT(*) - COUNT(arr_time)
                AS missing_arr_time,

            COUNT(*) - COUNT(dep_delay)
                AS missing_dep_delay,

            COUNT(*) - COUNT(arr_delay)
                AS missing_arr_delay,

            COUNT(*) - COUNT(arr_del15)
                AS missing_arr_del15,

            COUNT(*) - COUNT(air_time)
                AS missing_air_time,

            COUNT(*) - COUNT(tail_number)
                AS missing_tail_number

        FROM flight_status

        GROUP BY flight_outcome

        ORDER BY total_flights DESC
    """).show(truncate=False)


    # ==========================================
    # 6. CANCELLATION INFORMATION
    # ==========================================

    print("\n===== CANCELLATION INFORMATION COMPLETENESS =====")

    spark.sql("""
        SELECT

            cancelled,

            COUNT(*) AS total_flights,

            COUNT(cancellation_code)
                AS available_cancellation_codes,

            COUNT(*) - COUNT(cancellation_code)
                AS missing_cancellation_codes,

            COUNT(cancellation_reason)
                AS available_cancellation_reasons,

            COUNT(*) - COUNT(cancellation_reason)
                AS missing_cancellation_reasons

        FROM flights_raw

        GROUP BY cancelled

        ORDER BY cancelled
    """).show(truncate=False)


    # ==========================================
    # 7. DELAY CAUSE INFORMATION
    # ==========================================

    print("\n===== DELAY CAUSE INFORMATION COMPLETENESS =====")

    spark.sql("""
        SELECT

            arr_del15,

            COUNT(*) AS total_flights,

            COUNT(*) - COUNT(carrier_delay)
                AS missing_carrier_delay,

            COUNT(*) - COUNT(weather_delay)
                AS missing_weather_delay,

            COUNT(*) - COUNT(nas_delay)
                AS missing_nas_delay,

            COUNT(*) - COUNT(security_delay)
                AS missing_security_delay,

            COUNT(*) - COUNT(late_aircraft_delay)
                AS missing_late_aircraft_delay

        FROM flights_raw

        GROUP BY arr_del15

        ORDER BY arr_del15
    """).show(truncate=False)


    # ==========================================
    # 8. CRITICAL ATTRIBUTE COMPLETENESS
    # ==========================================

    print("\n===== CRITICAL ATTRIBUTE COMPLETENESS =====")

    spark.sql("""
        SELECT

            attribute,

            valid_records,

            missing_records,

            ROUND(
                valid_records * 100.0 /
                total_records,
                4
            ) AS completeness_percentage

        FROM missing_summary

        WHERE attribute IN (

            'flight_date',
            'airline_code',
            'flight_number',
            'origin',
            'dest',
            'sched_dep_time',
            'sched_arr_time',
            'distance',
            'cancelled',
            'diverted'

        )

        ORDER BY attribute
    """).show(20, truncate=False)


    # ==========================================
    # 9. INTERNAL DATA VALIDATION
    # ==========================================

    assert missing_summary.count() == 40

    invalid_counts = spark.sql("""
        SELECT COUNT(*) AS invalid_attributes

        FROM missing_summary

        WHERE valid_records + missing_records
              <> total_records

           OR total_records <> 500000

           OR missing_percentage < 0

           OR missing_percentage > 100
    """).first()["invalid_attributes"]

    assert invalid_counts == 0


finally:

    spark.catalog.clearCache()

    spark.stop()
