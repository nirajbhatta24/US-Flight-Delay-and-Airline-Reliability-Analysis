
from flight_common import create_spark

from flight_cleaning import register_cleaned_view


spark = create_spark(
    "US Flight Analysis - Spark SQL Data Cleaning"
)


try:

    df = register_cleaned_view(spark)

    spark.catalog.cacheTable("flights_cleaned")


    # ==========================================
    # 1. CLEANED DATASET DIMENSIONS
    # ==========================================

    print("\n===== CLEANED DATASET DIMENSIONS =====")

    total_records = spark.sql("""

        SELECT COUNT(*) AS total_records

        FROM flights_cleaned

    """).first()["total_records"]

    print("Total Records:", total_records)
    print("Original Attributes: 40")
    print("Cleaned Dataset Attributes:", len(df.columns))


    # ==========================================
    # 2. SCHEDULED DURATION BEFORE AND AFTER
    # ==========================================

    print("\n===== SCHEDULED DURATION CORRECTION =====")

    spark.sql("""

        SELECT

            flight_date,
            airline_code,
            flight_number,
            origin,
            dest,

            sched_elapsed_time_original
                AS original_duration,

            sched_elapsed_time
                AS cleaned_duration,

            invalid_sched_duration_flag

        FROM flights_cleaned

        WHERE invalid_sched_duration_flag = 1

    """).show(truncate=False)


    # ==========================================
    # 3. CLEANING IMPACT ASSESSMENT
    # ==========================================

    print("\n===== CLEANING IMPACT ASSESSMENT =====")

    spark.sql("""

        SELECT

            'Before Cleaning' AS processing_stage,

            COUNT_IF(sched_elapsed_time <= 0)
                AS invalid_durations,

            COUNT_IF(sched_elapsed_time IS NULL)
                AS missing_durations,

            MIN(sched_elapsed_time)
                AS minimum_duration,

            ROUND(AVG(sched_elapsed_time), 4)
                AS mean_duration

        FROM flights_raw


        UNION ALL


        SELECT

            'After Cleaning',

            COUNT_IF(sched_elapsed_time <= 0),

            COUNT_IF(sched_elapsed_time IS NULL),

            MIN(sched_elapsed_time),

            ROUND(AVG(sched_elapsed_time), 4)

        FROM flights_cleaned

    """).show(truncate=False)


    # ==========================================
    # 4. DATA QUALITY FLAG DISTRIBUTION
    # ==========================================

    print("\n===== DATA QUALITY FLAG DISTRIBUTION =====")

    flag_summary = spark.sql("""

        SELECT

            SUM(invalid_sched_duration_flag)
                AS invalid_duration_records,

            SUM(arrival_arithmetic_mismatch_flag)
                AS arithmetic_mismatch_records,

            SUM(delay_cause_mismatch_flag)
                AS delay_cause_mismatch_records,

            COUNT_IF(quality_issue_count > 0)
                AS flagged_records,

            COUNT_IF(quality_issue_count = 0)
                AS unflagged_records

        FROM flights_cleaned

    """)

    flag_summary.show(truncate=False)


    # ==========================================
    # 5. FLAGGED FLIGHT RECORDS
    # ==========================================

    print("\n===== FLAGGED FLIGHT RECORDS =====")

    spark.sql("""

        SELECT

            flight_date,
            airline_code,
            flight_number,
            origin,
            dest,

            invalid_sched_duration_flag,

            arrival_arithmetic_mismatch_flag,

            delay_cause_mismatch_flag,

            quality_issue_count

        FROM flights_cleaned

        WHERE quality_issue_count > 0

        ORDER BY flight_date,
                 airline_code,
                 flight_number

    """).show(30, truncate=False)


    # ==========================================
    # 6. EXTREME DELAY FLAG DISTRIBUTION
    # ==========================================

    print("\n===== EXTREME ARRIVAL DELAY DISTRIBUTION =====")

    spark.sql("""

        SELECT

            CASE

                WHEN extreme_arrival_delay_flag = 1
                    THEN 'Extreme Delay'

                WHEN extreme_arrival_delay_flag = 0
                    THEN 'Below 120 Minutes'

                ELSE 'Arrival Delay Unavailable'

            END AS delay_status,

            COUNT(*) AS total_flights

        FROM flights_cleaned

        GROUP BY extreme_arrival_delay_flag

        ORDER BY total_flights DESC

    """).show(truncate=False)


    # ==========================================
    # 7. OPERATIONAL NULL PRESERVATION
    # ==========================================

    print("\n===== MISSING VALUE PRESERVATION =====")

    spark.sql("""

        SELECT

            'Before Cleaning' AS processing_stage,

            COUNT_IF(arr_delay IS NULL)
                AS missing_arr_delay,

            COUNT_IF(dep_delay IS NULL)
                AS missing_dep_delay,

            COUNT_IF(cancellation_reason IS NULL)
                AS missing_cancel_reason,

            COUNT_IF(carrier_delay IS NULL)
                AS missing_carrier_delay

        FROM flights_raw


        UNION ALL


        SELECT

            'After Cleaning',

            COUNT_IF(arr_delay IS NULL),

            COUNT_IF(dep_delay IS NULL),

            COUNT_IF(cancellation_reason IS NULL),

            COUNT_IF(carrier_delay IS NULL)

        FROM flights_cleaned

    """).show(truncate=False)


    # ==========================================
    # 8. CLEANED DATASET SCHEMA
    # ==========================================

    print("\n===== NEW AUDIT ATTRIBUTES =====")

    spark.sql("""

        DESCRIBE TABLE flights_cleaned

    """).createOrReplaceTempView("cleaned_schema")

    spark.sql("""

        SELECT col_name, data_type

        FROM cleaned_schema

        WHERE col_name IN (

            'sched_elapsed_time_original',

            'invalid_sched_duration_flag',

            'arrival_arithmetic_mismatch_flag',

            'delay_cause_mismatch_flag',

            'quality_issue_count',

            'extreme_arrival_delay_flag'

        )

    """).show(truncate=False)


    # ==========================================
    # 9. SILENT INTERNAL VALIDATION
    # ==========================================

    assert total_records == 500000

    assert len(df.columns) == 46

    assert df.columns[:40] == spark.table(
        "flights_raw"
    ).columns

    flags = flag_summary.first()

    assert flags["invalid_duration_records"] == 1

    assert flags["arithmetic_mismatch_records"] == 8

    assert flags["delay_cause_mismatch_records"] == 5

    assert flags["flagged_records"] == 14

    assert flags["unflagged_records"] == 499986

    assert spark.sql("""

        SELECT COUNT(*) AS invalid_records

        FROM flights_cleaned

        WHERE sched_elapsed_time <= 0

    """).first()["invalid_records"] == 0

    assert spark.sql("""

        SELECT COUNT(*) AS missing_records

        FROM flights_cleaned

        WHERE sched_elapsed_time IS NULL

    """).first()["missing_records"] == 1


finally:

    spark.catalog.clearCache()

    spark.stop()
