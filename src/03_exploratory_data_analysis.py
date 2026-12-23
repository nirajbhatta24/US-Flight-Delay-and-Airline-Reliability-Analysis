
from time import perf_counter

from flight_common import (
    create_spark,
    register_raw_view
)


spark = create_spark(
    "US Flight Analysis - Spark SQL EDA"
)


try:

    start_time = perf_counter()

    print("\n===== SPARK SQL EXPLORATORY DATA ANALYSIS =====")

    # 1. Load and register original dataset
    df = register_raw_view(spark)

    # Cache the dataset for repeated SQL queries
    spark.catalog.cacheTable("flights_raw")

    total_records = spark.sql("""
        SELECT COUNT(*) AS total_records
        FROM flights_raw
    """).first()["total_records"]

    assert total_records == 500000

    print("Total Records:", total_records)
    print("Total Attributes:", len(df.columns))
    print("Dataset Cached: PASS")


    # ======================================
    # 2. NUMERICAL DESCRIPTIVE STATISTICS
    # ======================================

    print("\n===== NUMERICAL DESCRIPTIVE STATISTICS =====")

    numerical_columns = [
        "distance",
        "sched_elapsed_time",
        "actual_elapsed_time",
        "air_time",
        "dep_delay",
        "arr_delay",
        "taxi_out",
        "taxi_in"
    ]

    queries = []

    for column in numerical_columns:

        queries.append(f"""
            SELECT
                '{column}' AS attribute,

                COUNT(`{column}`)
                    AS valid_records,

                ROUND(AVG(`{column}`), 2)
                    AS mean,

                MIN(`{column}`)
                    AS minimum,

                PERCENTILE_APPROX(
                    `{column}`, 0.5, 10000
                ) AS median,

                MAX(`{column}`)
                    AS maximum,

                ROUND(
                    STDDEV_SAMP(`{column}`), 2
                ) AS standard_deviation

            FROM flights_raw
        """)

    statistics = spark.sql(
        " UNION ALL ".join(queries)
    )

    statistics.show(20, truncate=False)


    # ======================================
    # 3. AIRLINE DISTRIBUTION
    # ======================================

    print("\n===== AIRLINE FLIGHT DISTRIBUTION =====")

    airline_distribution = spark.sql("""
        WITH airline_counts AS (

            SELECT
                airline_code,
                airline,
                COUNT(*) AS total_flights
            FROM flights_raw
            GROUP BY airline_code, airline

        )

        SELECT
            DENSE_RANK() OVER (
                ORDER BY total_flights DESC
            ) AS airline_rank,

            airline_code,
            airline,
            total_flights,

            ROUND(
                total_flights * 100.0 /
                SUM(total_flights) OVER (),
                2
            ) AS sample_percentage

        FROM airline_counts

        ORDER BY airline_rank, airline_code
    """)

    airline_distribution.show(
        20, truncate=False
    )


    # ======================================
    # 4. TOP ORIGIN AIRPORTS
    # ======================================

    print("\n===== TOP 15 ORIGIN AIRPORTS =====")

    spark.sql("""
        SELECT
            origin,
            COUNT(*) AS departing_flights

        FROM flights_raw

        GROUP BY origin

        ORDER BY departing_flights DESC, origin

        LIMIT 15
    """).show(15, truncate=False)


    # ======================================
    # 5. TOP DESTINATION AIRPORTS
    # ======================================

    print("\n===== TOP 15 DESTINATION AIRPORTS =====")

    spark.sql("""
        SELECT
            dest,
            COUNT(*) AS arriving_flights

        FROM flights_raw

        GROUP BY dest

        ORDER BY arriving_flights DESC, dest

        LIMIT 15
    """).show(15, truncate=False)


    # ======================================
    # 6. DIRECTIONAL ROUTE DISTRIBUTION
    # ======================================

    print("\n===== TOP 15 DIRECTIONAL ROUTES =====")

    spark.sql("""
        SELECT
            CONCAT(origin, '-', dest) AS route,

            origin,
            dest,

            COUNT(*) AS total_flights,

            ROUND(AVG(distance), 2)
                AS mean_distance

        FROM flights_raw

        GROUP BY origin, dest

        ORDER BY total_flights DESC, route

        LIMIT 15
    """).show(15, truncate=False)


    # ======================================
    # 7. MONTHLY FLIGHT DISTRIBUTION
    # ======================================

    print("\n===== MONTHLY FLIGHT DISTRIBUTION =====")

    monthly_distribution = spark.sql("""
        SELECT
            TRUNC(flight_date, 'MONTH')
                AS month_start,

            COUNT(*) AS total_flights

        FROM flights_raw

        GROUP BY TRUNC(flight_date, 'MONTH')

        ORDER BY month_start
    """)

    monthly_distribution.show(
        20, truncate=False
    )


    # ======================================
    # 8. WEEKDAY FLIGHT DISTRIBUTION
    # ======================================

    print("\n===== WEEKDAY FLIGHT DISTRIBUTION =====")

    weekday_distribution = spark.sql("""
        SELECT
            day_of_week,

            DATE_FORMAT(flight_date, 'EEEE')
                AS weekday_name,

            COUNT(*) AS total_flights

        FROM flights_raw

        GROUP BY
            day_of_week,
            DATE_FORMAT(flight_date, 'EEEE')

        ORDER BY day_of_week, weekday_name
    """)

    weekday_distribution.show(
        14, truncate=False
    )


    # ======================================
    # 9. FLIGHT OUTCOME DISTRIBUTION
    # ======================================

    print("\n===== FLIGHT OUTCOME DISTRIBUTION =====")

    flight_outcomes = spark.sql("""
        WITH classified_flights AS (

            SELECT

                CASE

                    WHEN cancelled = 1
                         AND diverted = 1
                        THEN 'Conflicting Flags'

                    WHEN cancelled = 1
                         AND diverted = 0
                        THEN 'Cancelled'

                    WHEN cancelled = 0
                         AND diverted = 1
                        THEN 'Diverted'

                    WHEN cancelled = 0
                         AND diverted = 0
                        THEN 'Completed'

                    ELSE 'Unknown'

                END AS flight_outcome

            FROM flights_raw

        )

        SELECT
            flight_outcome,

            COUNT(*) AS total_flights,

            ROUND(
                COUNT(*) * 100.0 /
                SUM(COUNT(*)) OVER (),
                2
            ) AS percentage

        FROM classified_flights

        GROUP BY flight_outcome

        ORDER BY total_flights DESC
    """)

    flight_outcomes.show(truncate=False)


    # ======================================
    # 10. ARRIVAL DELAY DISTRIBUTION
    # ======================================

    print("\n===== ARRIVAL DELAY DISTRIBUTION =====")

    arrival_distribution = spark.sql("""
        WITH delay_categories AS (

            SELECT

                CASE

                    WHEN arr_delay IS NULL
                        THEN 'Unavailable'

                    WHEN arr_delay < 0
                        THEN 'Early Arrival'

                    WHEN arr_delay = 0
                        THEN 'Exactly On Time'

                    WHEN arr_delay BETWEEN 1 AND 14
                        THEN 'Minor Delay (1-14)'

                    WHEN arr_delay BETWEEN 15 AND 59
                        THEN 'Moderate Delay (15-59)'

                    WHEN arr_delay BETWEEN 60 AND 119
                        THEN 'Severe Delay (60-119)'

                    WHEN arr_delay >= 120
                        THEN 'Extreme Delay (120+)'

                    ELSE 'Unknown'

                END AS delay_category

            FROM flights_raw

            WHERE cancelled = 0
              AND diverted = 0

        )

        SELECT
            delay_category,

            COUNT(*) AS flight_count,

            ROUND(
                COUNT(*) * 100.0 /
                SUM(COUNT(*)) OVER (),
                2
            ) AS percentage

        FROM delay_categories

        GROUP BY delay_category

        ORDER BY flight_count DESC
    """)

    arrival_distribution.show(
        truncate=False
    )


    # ======================================
    # 11. INITIAL RELIABILITY STATISTICS
    # ======================================

    print("\n===== INITIAL RELIABILITY STATISTICS =====")

    reliability = spark.sql("""
        SELECT

            COUNT(*) AS total_flights,

            SUM(
                CASE WHEN cancelled = 1
                    THEN 1 ELSE 0 END
            ) AS cancelled_flights,

            SUM(
                CASE WHEN diverted = 1
                    THEN 1 ELSE 0 END
            ) AS diverted_flights,

            SUM(
                CASE
                    WHEN cancelled = 0
                     AND diverted = 0
                     AND arr_del15 IN (0, 1)
                    THEN 1 ELSE 0
                END
            ) AS eligible_completed,

            SUM(
                CASE
                    WHEN cancelled = 0
                     AND diverted = 0
                     AND arr_del15 = 1
                    THEN 1 ELSE 0
                END
            ) AS delayed_flights,

            ROUND(
                AVG(
                    CASE
                        WHEN cancelled = 0
                         AND diverted = 0
                        THEN arr_delay
                    END
                ),
                2
            ) AS mean_arrival_delay

        FROM flights_raw
    """)

    reliability.show(truncate=False)


    # ======================================
    # 12. SQL AGGREGATION VALIDATION
    # ======================================

    airline_distribution.createOrReplaceTempView(
        "eda_airline_distribution"
    )

    monthly_distribution.createOrReplaceTempView(
        "eda_monthly_distribution"
    )

    weekday_distribution.createOrReplaceTempView(
        "eda_weekday_distribution"
    )

    flight_outcomes.createOrReplaceTempView(
        "eda_flight_outcomes"
    )

    arrival_distribution.createOrReplaceTempView(
        "eda_arrival_distribution"
    )

    print("\n===== EDA RECONCILIATION =====")

    reconciliation = spark.sql("""
        SELECT
            'Airline Distribution' AS analysis,
            SUM(total_flights) AS record_count
        FROM eda_airline_distribution

        UNION ALL

        SELECT
            'Monthly Distribution',
            SUM(total_flights)
        FROM eda_monthly_distribution

        UNION ALL

        SELECT
            'Weekday Distribution',
            SUM(total_flights)
        FROM eda_weekday_distribution

        UNION ALL

        SELECT
            'Flight Outcomes',
            SUM(total_flights)
        FROM eda_flight_outcomes
    """)

    reconciliation.show(truncate=False)

    for row in reconciliation.collect():

        assert row["record_count"] == total_records

    completed_records = spark.sql("""
        SELECT COUNT(*) AS total
        FROM flights_raw
        WHERE cancelled = 0
          AND diverted = 0
    """).first()["total"]

    arrival_records = spark.sql("""
        SELECT SUM(flight_count) AS total
        FROM eda_arrival_distribution
    """).first()["total"]

    assert arrival_records == completed_records

    assert statistics.count() == 8
    assert monthly_distribution.count() == 20
    assert weekday_distribution.count() == 7


    # ======================================
    # 13. FINAL VALIDATION
    # ======================================

    print("\n===== EXPLORATORY ANALYSIS ASSERTIONS =====")

    print("Original Record Count: PASS")
    print("Numerical Statistics Coverage: PASS")
    print("Airline Distribution Reconciliation: PASS")
    print("Monthly Distribution Validation: PASS")
    print("Weekday Distribution Validation: PASS")
    print("Flight Outcome Reconciliation: PASS")
    print("Arrival Distribution Reconciliation: PASS")

    print("\nOriginal Records:", total_records)
    print("Original Attributes:", len(df.columns))
    print("Original Dataset Modified: NO")
    print("Records Removed: 0")
    print("Machine Learning Performed: NO")

    print(
        "Total Analysis Time (seconds):",
        round(perf_counter() - start_time, 2)
    )

    print("\nExploratory data analysis completed successfully.")


finally:

    spark.catalog.clearCache()

    spark.stop()
