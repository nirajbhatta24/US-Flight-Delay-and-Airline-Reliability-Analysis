
from time import perf_counter
from collections import Counter

from flight_common import (
    create_spark,
    register_raw_view,
    RAW_DATA_PATH,
    FLIGHT_SCHEMA
)


spark = create_spark(
    "US Flight Analysis - Dataset Loading"
)


try:

    print("\n===== ORIGINAL DATASET LOADING =====")

    start_time = perf_counter()

    print("Dataset Path:", RAW_DATA_PATH)

    # Load dataset and register SQL view
    df = register_raw_view(spark)

    print("Dataset Schema Defined: PASS")


    # ======================================
    # SPARK SQL TABLE REGISTRATION
    # ======================================

    print("\n===== SPARK SQL TEMPORARY VIEW =====")

    spark.sql("""
        SHOW TABLES
    """).show(truncate=False)

    assert spark.catalog.tableExists("flights_raw")

    print("SQL View Registration: PASS")


    # ======================================
    # DATASET DIMENSIONS
    # ======================================

    print("\n===== DATASET DIMENSIONS =====")

    record_count = spark.sql("""
        SELECT
            COUNT(*) AS total_records
        FROM flights_raw
    """).first()["total_records"]

    attribute_count = len(df.columns)

    print("Total Records:", record_count)
    print("Total Attributes:", attribute_count)

    assert record_count == 500000
    assert attribute_count == 40


    # ======================================
    # DATASET SCHEMA
    # ======================================

    print("\n===== ORIGINAL DATASET SCHEMA =====")

    df.printSchema()


    # ======================================
    # SPARK SQL TABLE DESCRIPTION
    # ======================================

    print("\n===== SQL TABLE DESCRIPTION =====")

    spark.sql("""
        DESCRIBE TABLE flights_raw
    """).show(40, truncate=False)


    # ======================================
    # ATTRIBUTE DATA TYPE DISTRIBUTION
    # ======================================

    print("\n===== DATA TYPE DISTRIBUTION =====")

    type_distribution = Counter(
        data_type
        for _, data_type in df.dtypes
    )

    for data_type, count in type_distribution.items():

        print(f"{data_type}: {count}")

    print(
        "Unique Data Types:",
        len(type_distribution)
    )

    assert type_distribution["int"] == 27
    assert type_distribution["string"] == 12
    assert type_distribution["date"] == 1

    assert len(type_distribution) == 3


    # ======================================
    # COLUMN VALIDATION
    # ======================================

    print("\n===== SCHEMA VALIDATION =====")

    expected_columns = [
        field.name for field in FLIGHT_SCHEMA.fields
    ]

    actual_columns = df.columns

    assert expected_columns == actual_columns

    assert df.schema == FLIGHT_SCHEMA

    print("Expected Columns:", len(expected_columns))
    print("Actual Columns:", len(actual_columns))
    print("Column Names and Order: PASS")
    print("Data Type Validation: PASS")


    # ======================================
    # ORIGINAL DATA SAMPLE
    # ======================================

    print("\n===== ORIGINAL FLIGHT DATA SAMPLE =====")

    spark.sql("""
        SELECT
            flight_date,
            airline_code,
            flight_number,
            origin,
            dest,
            sched_dep_time,
            dep_delay,
            arr_delay,
            cancelled,
            diverted,
            distance
        FROM flights_raw
        LIMIT 20
    """).show(20, truncate=False)


    # ======================================
    # TEMPORAL COVERAGE
    # ======================================

    print("\n===== DATASET DATE COVERAGE =====")

    date_coverage = spark.sql("""
        SELECT
            MIN(flight_date) AS start_date,
            MAX(flight_date) AS end_date,
            COUNT(DISTINCT flight_date) AS unique_days,
            COUNT(DISTINCT year) AS unique_years
        FROM flights_raw
    """)

    date_coverage.show(truncate=False)

    dates = date_coverage.first()

    assert str(dates["start_date"]) == "2025-01-01"
    assert str(dates["end_date"]) == "2026-08-31"
    assert dates["unique_days"] == 608
    assert dates["unique_years"] == 2


    # ======================================
    # ANNUAL FLIGHT DISTRIBUTION
    # ======================================

    print("\n===== ANNUAL FLIGHT DISTRIBUTION =====")

    spark.sql("""
        SELECT
            year,
            COUNT(*) AS total_flights
        FROM flights_raw
        GROUP BY year
        ORDER BY year
    """).show(truncate=False)


    # ======================================
    # BASIC GEOGRAPHICAL COVERAGE
    # ======================================

    print("\n===== BASIC DATASET COVERAGE =====")

    coverage = spark.sql("""
        SELECT
            COUNT(DISTINCT airline_code)
                AS unique_airlines,

            COUNT(DISTINCT origin)
                AS origin_airports,

            COUNT(DISTINCT dest)
                AS destination_airports,

            COUNT(DISTINCT origin, dest)
                AS directional_routes

        FROM flights_raw
    """)

    coverage.show(truncate=False)

    coverage_result = coverage.first()

    assert coverage_result["unique_airlines"] == 14
    assert coverage_result["origin_airports"] == 357
    assert coverage_result["destination_airports"] == 357
    assert coverage_result["directional_routes"] == 6840


    # ======================================
    # SPARK PARTITION INFORMATION
    # ======================================

    print("\n===== SPARK PARTITION INFORMATION =====")

    print("Input Partitions:", df.rdd.getNumPartitions())

    print(
        "Shuffle Partitions:",
        spark.conf.get("spark.sql.shuffle.partitions")
    )


    # ======================================
    # SPARK SQL EXECUTION PLAN
    # ======================================

    print("\n===== SPARK SQL EXECUTION PLAN =====")

    query = spark.sql("""
        SELECT
            airline_code,
            COUNT(*) AS total_flights
        FROM flights_raw
        GROUP BY airline_code
        ORDER BY total_flights DESC
    """)

    query.explain(mode="formatted")


    # ======================================
    # FINAL VALIDATION
    # ======================================

    elapsed_seconds = perf_counter() - start_time

    print("\n===== DATASET LOADING ASSERTIONS =====")

    print("Raw Dataset Loading: PASS")
    print("SQL Temporary View: PASS")
    print("Record Count: PASS")
    print("Attribute Count: PASS")
    print("Column Names and Order: PASS")
    print("Data Type Distribution: PASS")
    print("Temporal Coverage: PASS")
    print("Dataset Coverage: PASS")

    print("\nTotal Records:", record_count)
    print("Total Attributes:", attribute_count)
    print("Original Dataset Modified: NO")

    print(
        "Total Inspection Time (seconds):",
        round(elapsed_seconds, 2)
    )

    print("\nDataset loading completed successfully.")


finally:

    spark.stop()
