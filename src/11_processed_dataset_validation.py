
from flight_common import create_spark

from flight_features import register_analytical_view


spark = create_spark(
    "US Flight Analysis - Processed Dataset Validation"
)


try:

    df = register_analytical_view(spark)

    spark.catalog.cacheTable("flights_analytical")

    raw_columns = spark.table("flights_raw").columns

    analytical_columns = df.columns


    # ==========================================
    # 1. DATASET DIMENSION VALIDATION
    # ==========================================

    print("\n===== DATASET DIMENSION COMPARISON =====")

    spark.sql(f"""

        SELECT

            'Raw Dataset' AS dataset,

            COUNT(*) AS total_records,

            {len(raw_columns)} AS total_attributes

        FROM flights_raw


        UNION ALL


        SELECT

            'Cleaned Dataset',

            COUNT(*),

            {len(spark.table("flights_cleaned").columns)}

        FROM flights_cleaned


        UNION ALL


        SELECT

            'Analytical Dataset',

            COUNT(*),

            {len(analytical_columns)}

        FROM flights_analytical

    """).show(truncate=False)


    # ==========================================
    # 2. ORIGINAL ATTRIBUTE PRESERVATION
    # ==========================================

    print("\n===== ATTRIBUTE PRESERVATION =====")

    preserved_columns = [

        column

        for column in raw_columns

        if column in analytical_columns

    ]

    print(
        "Original Attributes Retained:",
        len(preserved_columns)
    )

    print(
        "Original Attribute Retention (%):",
        len(preserved_columns)
        / len(raw_columns) * 100
    )

    print(
        "Additional Attributes:",
        len(analytical_columns) - len(raw_columns)
    )


    # ==========================================
    # 3. RECORD UNIQUENESS
    # ==========================================

    print("\n===== PROCESSED DATASET UNIQUENESS =====")

    uniqueness = spark.sql("""

        SELECT

            COUNT(*) AS total_records,

            COUNT(DISTINCT STRUCT(

                flight_date,
                airline_code,
                flight_number,
                origin,
                dest,
                sched_dep_time

            )) AS unique_flight_identifiers,

            COUNT(*) - COUNT(DISTINCT STRUCT(

                flight_date,
                airline_code,
                flight_number,
                origin,
                dest,
                sched_dep_time

            )) AS duplicate_records

        FROM flights_analytical

    """)

    uniqueness.show(truncate=False)


    # ==========================================
    # 4. ORIGINAL DATA INTEGRITY
    # ==========================================

    key_columns = [

        "flight_date",
        "airline_code",
        "flight_number",
        "origin",
        "dest",
        "sched_dep_time"

    ]

    join_condition = " AND ".join(

        f"r.`{column}` <=> a.`{column}`"

        for column in key_columns

    )

    comparison_conditions = []

    for column in raw_columns:

        if column == "sched_elapsed_time":

            comparison_conditions.append("""

                NOT (

                    r.sched_elapsed_time <=>

                    a.sched_elapsed_time_original

                )

                OR NOT (

                    a.sched_elapsed_time <=>

                    CASE

                        WHEN r.sched_elapsed_time <= 0
                            THEN CAST(NULL AS INT)

                        ELSE r.sched_elapsed_time

                    END

                )

            """)

        else:

            comparison_conditions.append(

                f"NOT (r.`{column}` <=> a.`{column}`)"

            )

    mismatch_condition = " OR ".join(

        f"({condition})"

        for condition in comparison_conditions

    )


    print("\n===== ORIGINAL DATA INTEGRITY =====")

    integrity = spark.sql(f"""

        SELECT

            COUNT(*) AS matched_flight_records,

            COUNT_IF(
                {mismatch_condition}
            ) AS unexpected_data_changes

        FROM flights_raw r

        INNER JOIN flights_analytical a

            ON {join_condition}

    """)

    integrity.show(truncate=False)


    # ==========================================
    # 5. TEMPORAL FEATURE VALIDATION
    # ==========================================

    print("\n===== TEMPORAL FEATURE VALIDATION =====")

    temporal_validation = spark.sql("""

        SELECT

            COUNT_IF(

                NOT (
                    month_start <=>
                    TRUNC(flight_date, 'MONTH')
                )

            ) AS invalid_month_start,

            COUNT_IF(

                NOT (
                    quarter <=> QUARTER(flight_date)
                )

            ) AS invalid_quarter,

            COUNT_IF(

                NOT (

                    weekday_name <=>
                    DATE_FORMAT(flight_date, 'EEEE')

                )

            ) AS invalid_weekday,

            COUNT_IF(

                sched_dep_minute_of_day IS NULL

                OR sched_dep_minute_of_day
                    NOT BETWEEN 0 AND 1439

            ) AS invalid_departure_minutes,

            COUNT_IF(

                sched_arr_minute_of_day IS NULL

                OR sched_arr_minute_of_day
                    NOT BETWEEN 0 AND 1439

            ) AS invalid_arrival_minutes,

            COUNT_IF(

                NOT (

                    sched_dep_hour <=>

                    CAST(
                        FLOOR(sched_dep_minute_of_day / 60)
                        AS INT
                    )

                )

            ) AS invalid_departure_hour,

            COUNT_IF(

                NOT (

                    sched_arr_hour <=>

                    CAST(
                        FLOOR(sched_arr_minute_of_day / 60)
                        AS INT
                    )

                )

            ) AS invalid_arrival_hour,

            COUNT_IF(

                NOT (

                    is_weekend <=>

                    CASE

                        WHEN day_of_week IN (6, 7)
                        THEN 1 ELSE 0

                    END

                )

            ) AS invalid_weekend_flag

        FROM flights_analytical

    """)

    temporal_validation.show(
        vertical=True,
        truncate=False
    )


    # ==========================================
    # 6. GEOGRAPHICAL FEATURE VALIDATION
    # ==========================================

    print("\n===== GEOGRAPHICAL FEATURE VALIDATION =====")

    geographical_validation = spark.sql("""

        SELECT

            COUNT(DISTINCT route_id)
                AS unique_routes,

            COUNT_IF(

                NOT (
                    route_id <=>
                    CONCAT(origin, '-', dest)
                )

            ) AS invalid_route_identifiers,

            COUNT_IF(

                NOT (

                    distance_band <=>

                    CASE

                        WHEN distance < 500
                            THEN 'Short Distance'

                        WHEN distance < 1500
                            THEN 'Medium Distance'

                        WHEN distance < 3000
                            THEN 'Long Distance'

                        ELSE 'Very Long Distance'

                    END

                )

            ) AS invalid_distance_categories

        FROM flights_analytical

    """)

    geographical_validation.show(truncate=False)


    # ==========================================
    # 7. OPERATIONAL FEATURE VALIDATION
    # ==========================================

    print("\n===== OPERATIONAL FEATURE VALIDATION =====")

    operational_validation = spark.sql("""

        SELECT

            COUNT_IF(

                NOT (

                    arrival_eligible_flag <=>

                    CASE

                        WHEN cancelled = 0
                         AND diverted = 0
                         AND arr_del15 IN (0, 1)
                         AND arr_delay IS NOT NULL

                        THEN 1 ELSE 0

                    END

                )

            ) AS invalid_eligibility_flags,

            COUNT_IF(

                NOT (

                    arrival_delayed_flag <=>

                    CASE

                        WHEN arrival_eligible_flag = 1
                        THEN arr_del15

                        ELSE CAST(NULL AS INT)

                    END

                )

            ) AS invalid_delayed_flags,

            COUNT_IF(

                NOT (

                    arrival_on_time_flag <=>

                    CASE

                        WHEN arrival_eligible_flag = 1
                        THEN 1 - arr_del15

                        ELSE CAST(NULL AS INT)

                    END

                )

            ) AS invalid_on_time_flags,

            COUNT_IF(

                NOT (

                    delay_recovery_minutes <=>

                    CASE

                        WHEN arrival_eligible_flag = 1
                         AND dep_delay IS NOT NULL

                        THEN dep_delay - arr_delay

                        ELSE CAST(NULL AS INT)

                    END

                )

            ) AS invalid_recovery_values,

            COUNT_IF(

                NOT (

                    recovered_to_on_time_flag <=>

                    CASE

                        WHEN arrival_eligible_flag = 1
                         AND dep_delay >= 15

                        THEN 1 - arr_del15

                        ELSE CAST(NULL AS INT)

                    END

                )

            ) AS invalid_recovered_flags,

            COUNT_IF(

                NOT (

                    positive_arrival_delay_minutes <=>

                    CASE

                        WHEN arrival_eligible_flag = 1

                        THEN GREATEST(arr_delay, 0)

                        ELSE CAST(NULL AS INT)

                    END

                )

            ) AS invalid_positive_delay_values

        FROM flights_analytical

    """)

    operational_validation.show(
        vertical=True,
        truncate=False
    )


    # ==========================================
    # 8. QUALITY FLAG PRESERVATION
    # ==========================================

    print("\n===== QUALITY FLAG PRESERVATION =====")

    quality = spark.sql("""

        SELECT

            SUM(invalid_sched_duration_flag)
                AS invalid_duration_flags,

            SUM(arrival_arithmetic_mismatch_flag)
                AS arithmetic_mismatch_flags,

            SUM(delay_cause_mismatch_flag)
                AS cause_mismatch_flags,

            COUNT_IF(quality_issue_count > 0)
                AS flagged_records,

            COUNT_IF(quality_issue_count = 0)
                AS unflagged_records,

            COUNT_IF(sched_elapsed_time <= 0)
                AS remaining_invalid_durations

        FROM flights_analytical

    """)

    quality.show(truncate=False)


    # ==========================================
    # 9. ENGINEERED ATTRIBUTE COMPLETENESS
    # ==========================================

    print("\n===== ENGINEERED ATTRIBUTE COMPLETENESS =====")

    additional_columns = [

        column

        for column in analytical_columns

        if column not in raw_columns

    ]

    aggregates = ", ".join(

        f"COUNT_IF(`{column}` IS NULL) AS missing_{i}"

        for i, column in enumerate(additional_columns)

    )

    stack_values = ", ".join(

        f"'{column}', missing_{i}"

        for i, column in enumerate(additional_columns)

    )

    spark.sql(f"""

        WITH missing_counts AS (

            SELECT

                COUNT(*) AS total_records,

                {aggregates}

            FROM flights_analytical

        ),

        summary AS (

            SELECT

                total_records,

                STACK(

                    {len(additional_columns)},

                    {stack_values}

                ) AS (

                    attribute,
                    missing_records

                )

            FROM missing_counts

        )

        SELECT

            attribute,
            missing_records,

            ROUND(

                missing_records * 100.0
                / total_records,

                4

            ) AS missing_percentage

        FROM summary

        ORDER BY missing_records DESC,
                 attribute

    """).show(30, truncate=False)


    # ==========================================
    # 10. FINAL DATASET SCHEMA DISTRIBUTION
    # ==========================================

    print("\n===== ANALYTICAL DATA TYPE DISTRIBUTION =====")

    spark.sql("""

        DESCRIBE TABLE flights_analytical

    """).createOrReplaceTempView(
        "analytical_schema"
    )

    spark.sql("""

        SELECT

            data_type,

            COUNT(*) AS total_attributes

        FROM analytical_schema

        GROUP BY data_type

        ORDER BY total_attributes DESC

    """).show(truncate=False)


    # ==========================================
    # SILENT INTERNAL VALIDATION
    # ==========================================

    assert len(raw_columns) == 40

    assert len(analytical_columns) == 70

    assert analytical_columns[:40] == raw_columns

    assert len(additional_columns) == 30

    unique_result = uniqueness.first()

    assert unique_result["total_records"] == 500000

    assert unique_result["duplicate_records"] == 0

    integrity_result = integrity.first()

    assert integrity_result["matched_flight_records"] == 500000

    assert integrity_result["unexpected_data_changes"] == 0

    assert all(

        value == 0

        for value in temporal_validation.first()

    )

    geography = geographical_validation.first()

    assert geography["unique_routes"] == 6840

    assert geography["invalid_route_identifiers"] == 0

    assert geography["invalid_distance_categories"] == 0

    assert all(

        value == 0

        for value in operational_validation.first()

    )

    quality_result = quality.first()

    assert quality_result["invalid_duration_flags"] == 1

    assert quality_result["arithmetic_mismatch_flags"] == 8

    assert quality_result["cause_mismatch_flags"] == 5

    assert quality_result["flagged_records"] == 14

    assert quality_result["unflagged_records"] == 499986

    assert quality_result["remaining_invalid_durations"] == 0


finally:

    spark.catalog.clearCache()

    spark.stop()
