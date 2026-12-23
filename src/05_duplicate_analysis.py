
from flight_common import (
    create_spark,
    register_raw_view
)


spark = create_spark(
    "US Flight Analysis - Duplicate Analysis"
)


try:

    df = register_raw_view(spark)


    # ==========================================
    # 1. EXACT DUPLICATE DETECTION
    # ==========================================

    print("\n===== EXACT DUPLICATE ANALYSIS =====")

    columns = ", ".join(
        f"`{column}`" for column in df.columns
    )

    exact_duplicates = spark.sql(f"""
        SELECT
            {columns},
            COUNT(*) AS occurrences

        FROM flights_raw

        GROUP BY {columns}

        HAVING COUNT(*) > 1
    """)

    exact_duplicates.createOrReplaceTempView(
        "exact_duplicates"
    )

    spark.catalog.cacheTable("exact_duplicates")

    exact_summary = spark.sql("""
        SELECT

            COUNT(*) AS duplicate_groups,

            COALESCE(
                SUM(occurrences), 0
            ) AS affected_records,

            COALESCE(
                SUM(occurrences - 1), 0
            ) AS excess_duplicate_records

        FROM exact_duplicates
    """)

    exact_summary.show(truncate=False)

    exact_result = exact_summary.first()

    if exact_result["duplicate_groups"] > 0:

        print("\n===== EXACT DUPLICATE SAMPLES =====")

        spark.sql("""
            SELECT *
            FROM exact_duplicates
            ORDER BY occurrences DESC
            LIMIT 20
        """).show(20, truncate=False)


    # ==========================================
    # 2. FLIGHT IDENTIFIER COMPLETENESS
    # ==========================================

    print("\n===== FLIGHT IDENTIFIER COMPLETENESS =====")

    key_completeness = spark.sql("""
        SELECT

            COUNT(*) AS total_records,

            SUM(
                CASE

                    WHEN flight_date IS NULL
                      OR airline_code IS NULL
                      OR flight_number IS NULL
                      OR origin IS NULL
                      OR dest IS NULL
                      OR sched_dep_time IS NULL

                    THEN 1 ELSE 0

                END
            ) AS incomplete_identifiers

        FROM flights_raw
    """)

    key_completeness.show(truncate=False)


    # ==========================================
    # 3. LOGICAL DUPLICATE DETECTION
    # ==========================================

    print("\n===== LOGICAL DUPLICATE ANALYSIS =====")

    logical_duplicates = spark.sql("""
        SELECT

            flight_date,
            airline_code,
            flight_number,
            origin,
            dest,
            sched_dep_time,

            COUNT(*) AS occurrences

        FROM flights_raw

        GROUP BY

            flight_date,
            airline_code,
            flight_number,
            origin,
            dest,
            sched_dep_time

        HAVING COUNT(*) > 1
    """)

    logical_duplicates.createOrReplaceTempView(
        "logical_duplicates"
    )

    spark.catalog.cacheTable("logical_duplicates")

    logical_summary = spark.sql("""
        SELECT

            COUNT(*) AS duplicate_groups,

            COALESCE(
                SUM(occurrences), 0
            ) AS affected_records,

            COALESCE(
                SUM(occurrences - 1), 0
            ) AS excess_duplicate_records

        FROM logical_duplicates
    """)

    logical_summary.show(truncate=False)

    logical_result = logical_summary.first()

    if logical_result["duplicate_groups"] > 0:

        print("\n===== LOGICAL DUPLICATE SAMPLES =====")

        spark.sql("""
            SELECT *
            FROM logical_duplicates
            ORDER BY occurrences DESC
            LIMIT 20
        """).show(20, truncate=False)


    # ==========================================
    # 4. DUPLICATE DISTRIBUTION BY AIRLINE
    # ==========================================

    print("\n===== LOGICAL DUPLICATES BY AIRLINE =====")

    spark.sql("""
        WITH airline_counts AS (

            SELECT

                airline_code,
                COUNT(*) AS total_flights

            FROM flights_raw

            GROUP BY airline_code
        ),

        airline_duplicates AS (

            SELECT

                airline_code,

                COUNT(*) AS duplicate_groups,

                SUM(occurrences - 1)
                    AS duplicate_records

            FROM logical_duplicates

            GROUP BY airline_code
        )

        SELECT

            a.airline_code,
            a.total_flights,

            COALESCE(d.duplicate_groups, 0)
                AS duplicate_groups,

            COALESCE(d.duplicate_records, 0)
                AS duplicate_records,

            ROUND(
                COALESCE(d.duplicate_records, 0)
                * 100.0 / a.total_flights,
                4
            ) AS duplicate_percentage

        FROM airline_counts a

        LEFT JOIN airline_duplicates d

            ON a.airline_code = d.airline_code

        ORDER BY duplicate_records DESC,
                 a.airline_code
    """).show(20, truncate=False)


    # ==========================================
    # 5. DATASET UNIQUENESS
    # ==========================================

    print("\n===== DATASET UNIQUENESS =====")

    uniqueness = spark.sql("""
        SELECT

            COUNT(*) AS total_records,

            COUNT(DISTINCT

                flight_date,
                airline_code,
                flight_number,
                origin,
                dest,
                sched_dep_time

            ) AS unique_flight_identifiers,

            ROUND(

                COUNT(DISTINCT

                    flight_date,
                    airline_code,
                    flight_number,
                    origin,
                    dest,
                    sched_dep_time

                ) * 100.0 / COUNT(*),

                4

            ) AS identifier_uniqueness_percentage

        FROM flights_raw
    """)

    uniqueness.show(truncate=False)


    # ==========================================
    # 6. INTERNAL DATA VALIDATION
    # ==========================================

    key_result = key_completeness.first()

    unique_result = uniqueness.first()

    assert key_result["incomplete_identifiers"] == 0

    assert unique_result["total_records"] == 500000

    assert (
        unique_result["unique_flight_identifiers"]
        + logical_result["excess_duplicate_records"]
        == unique_result["total_records"]
    )

    assert (
        exact_result["excess_duplicate_records"]
        <= logical_result["excess_duplicate_records"]
    )


finally:

    spark.catalog.clearCache()

    spark.stop()
