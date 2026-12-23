
from flight_common import (
    create_spark,
    register_raw_view
)


spark = create_spark(
    "US Flight Analysis - Data Quality Assessment"
)


try:

    df = register_raw_view(spark)


    # ==========================================
    # 1. PREPARE QUALITY EXPRESSIONS
    # ==========================================

    all_columns = ", ".join(
        f"`{column}`" for column in df.columns
    )

    missing_expression = " + ".join(
        f"(COUNT(*) - COUNT(`{column}`))"
        for column in df.columns
    )


    # ==========================================
    # 2. RECORD-LEVEL QUALITY FLAGS
    # ==========================================

    spark.sql("""
        CREATE OR REPLACE TEMP VIEW assessed_flights AS

        SELECT *,

            CASE
                WHEN sched_elapsed_time <= 0
                THEN 1 ELSE 0
            END AS invalid_duration_flag,

            CASE
                WHEN cancelled = 0
                 AND diverted = 0
                 AND sched_elapsed_time > 0
                 AND arr_delay IS NOT NULL
                 AND dep_delay IS NOT NULL
                 AND actual_elapsed_time IS NOT NULL

                 AND arr_delay <> (
                     dep_delay
                     + actual_elapsed_time
                     - sched_elapsed_time
                 )

                THEN 1 ELSE 0

            END AS arithmetic_mismatch_flag,

            CASE
                WHEN cancelled = 0
                 AND diverted = 0
                 AND arr_del15 = 1

                 AND arr_delay <> (
                     carrier_delay
                     + weather_delay
                     + nas_delay
                     + security_delay
                     + late_aircraft_delay
                 )

                THEN 1 ELSE 0

            END AS cause_mismatch_flag

        FROM flights_raw
    """)


    # ==========================================
    # 3. CONSOLIDATED DATA QUALITY METRICS
    # ==========================================

    spark.sql(f"""

        CREATE OR REPLACE TEMP VIEW quality_metrics AS

        SELECT

            COUNT(*) AS total_records,

            COUNT(*) * {len(df.columns)}
                AS total_cells,

            {missing_expression}
                AS missing_cells,

            COUNT(*) - COUNT(DISTINCT
                STRUCT({all_columns})
            ) AS exact_duplicates,

            COUNT(*) - COUNT(DISTINCT
                STRUCT(
                    flight_date,
                    airline_code,
                    flight_number,
                    origin,
                    dest,
                    sched_dep_time
                )
            ) AS logical_duplicates,

            COUNT_IF(

                flight_date IS NULL
                OR airline_code IS NULL
                OR flight_number IS NULL
                OR origin IS NULL
                OR dest IS NULL
                OR sched_dep_time IS NULL
                OR sched_arr_time IS NULL
                OR distance IS NULL
                OR cancelled IS NULL
                OR diverted IS NULL

            ) AS missing_critical_records,

            SUM(invalid_duration_flag)
                AS invalid_duration_records,

            SUM(arithmetic_mismatch_flag)
                AS arithmetic_mismatch_records,

            SUM(cause_mismatch_flag)
                AS cause_mismatch_records,

            COUNT_IF(

                invalid_duration_flag = 1
                OR arithmetic_mismatch_flag = 1
                OR cause_mismatch_flag = 1

            ) AS flagged_records,

            COUNT_IF(

                invalid_duration_flag = 0
                AND arithmetic_mismatch_flag = 0
                AND cause_mismatch_flag = 0

            ) AS unflagged_records

        FROM assessed_flights

    """)

    spark.catalog.cacheTable("quality_metrics")


    # ==========================================
    # 4. DATA QUALITY SUMMARY
    # ==========================================

    print("\n===== CONSOLIDATED DATA QUALITY SUMMARY =====")

    spark.sql("""
        WITH summary AS (

            SELECT STACK(

                9,

                'Missing data cells',
                missing_cells,
                total_cells,

                'Available data cells',
                total_cells - missing_cells,
                total_cells,

                'Exact duplicate records',
                exact_duplicates,
                total_records,

                'Logical duplicate records',
                logical_duplicates,
                total_records,

                'Missing critical attributes',
                missing_critical_records,
                total_records,

                'Invalid scheduled duration',
                invalid_duration_records,
                total_records,

                'Arrival arithmetic mismatch',
                arithmetic_mismatch_records,
                total_records,

                'Delay cause mismatch',
                cause_mismatch_records,
                total_records,

                'Records requiring review',
                flagged_records,
                total_records

            ) AS (

                quality_indicator,
                record_count,
                reference_total

            )

            FROM quality_metrics
        )

        SELECT

            quality_indicator,
            record_count,
            reference_total,

            ROUND(
                record_count * 100.0 /
                reference_total,
                4
            ) AS percentage

        FROM summary

    """).show(20, truncate=False)


    # ==========================================
    # 5. DATA QUALITY BY FLIGHT OUTCOME
    # ==========================================

    print("\n===== DATA QUALITY BY FLIGHT OUTCOME =====")

    spark.sql("""
        WITH classified_flights AS (

            SELECT *,

                CASE
                    WHEN cancelled = 1
                     AND diverted = 0
                        THEN 'Cancelled'

                    WHEN cancelled = 0
                     AND diverted = 1
                        THEN 'Diverted'

                    WHEN cancelled = 0
                     AND diverted = 0
                        THEN 'Completed'

                    ELSE 'Unknown or Conflicting'

                END AS flight_outcome

            FROM assessed_flights
        )

        SELECT

            flight_outcome,

            COUNT(*) AS total_flights,

            SUM(invalid_duration_flag)
                AS invalid_duration,

            SUM(arithmetic_mismatch_flag)
                AS arithmetic_mismatch,

            SUM(cause_mismatch_flag)
                AS cause_mismatch,

            COUNT_IF(

                invalid_duration_flag = 1
                OR arithmetic_mismatch_flag = 1
                OR cause_mismatch_flag = 1

            ) AS flagged_flights

        FROM classified_flights

        GROUP BY flight_outcome

        ORDER BY total_flights DESC

    """).show(truncate=False)


    # ==========================================
    # 6. DATA QUALITY BY AIRLINE
    # ==========================================

    print("\n===== DATA QUALITY BY AIRLINE =====")

    spark.sql("""
        SELECT

            airline_code,

            COUNT(*) AS total_flights,

            SUM(invalid_duration_flag)
                AS invalid_duration,

            SUM(arithmetic_mismatch_flag)
                AS arithmetic_mismatch,

            SUM(cause_mismatch_flag)
                AS cause_mismatch,

            COUNT_IF(

                invalid_duration_flag = 1
                OR arithmetic_mismatch_flag = 1
                OR cause_mismatch_flag = 1

            ) AS flagged_flights,

            ROUND(

                COUNT_IF(

                    invalid_duration_flag = 1
                    OR arithmetic_mismatch_flag = 1
                    OR cause_mismatch_flag = 1

                ) * 100.0 / COUNT(*),

                4

            ) AS flagged_percentage

        FROM assessed_flights

        GROUP BY airline_code

        ORDER BY flagged_flights DESC,
                 airline_code

    """).show(20, truncate=False)


    # ==========================================
    # 7. RECORD-LEVEL QUALITY ASSESSMENT
    # ==========================================

    print("\n===== RECORD-LEVEL QUALITY ASSESSMENT =====")

    spark.sql("""
        SELECT

            total_records,
            flagged_records,
            unflagged_records,

            ROUND(
                unflagged_records * 100.0 /
                total_records,
                4
            ) AS consistency_percentage

        FROM quality_metrics

    """).show(truncate=False)


    # Silent internal validation

    metrics = spark.sql("""
        SELECT *
        FROM quality_metrics
    """).first()

    assert metrics["total_records"] == 500000

    assert (
        metrics["flagged_records"]
        + metrics["unflagged_records"]
        == metrics["total_records"]
    )


finally:

    spark.catalog.clearCache()

    spark.stop()
