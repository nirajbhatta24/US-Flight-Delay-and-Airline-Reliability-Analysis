from pyspark.sql import functions as F

from flight_common import create_spark
from flight_storage import load_analytical_data

spark = create_spark("Airline Monthly Coverage Validation")

df = load_analytical_data(spark)

# Identify all airlines and months
airlines = df.select(
    "airline_code", "airline"
).distinct()

months = df.select("month_start").distinct()

# Generate every possible airline-month combination
expected_coverage = airlines.crossJoin(months)

# Calculate actual monthly airline coverage
actual_coverage = df.groupBy(
    "airline_code", "month_start"
).agg(
    F.count("*").alias("total_flights"),
    F.sum("arrival_eligible_flag").alias("completed_flights"),
    F.sum("arrival_delayed_flag").alias("delayed_flights")
)

# Compare expected and actual coverage
coverage = expected_coverage.join(
    actual_coverage,
    ["airline_code", "month_start"],
    "left"
).fillna(
    0,
    subset=[
        "total_flights",
        "completed_flights",
        "delayed_flights"
    ]
)

coverage = coverage.withColumn(
    "arrival_delay_rate_pct",
    F.when(
        F.col("completed_flights") > 0,
        F.round(
            F.col("delayed_flights")
            / F.col("completed_flights") * 100,
            2
        )
    )
)

coverage = coverage.withColumn(
    "coverage_status",
    F.when(
        F.col("total_flights") == 0,
        "No Flight Records"
    ).when(
        F.col("completed_flights") == 0,
        "No Eligible Arrivals"
    ).otherwise("Available")
)

print("\n===== AIRLINE MONTHLY COVERAGE SUMMARY =====")

coverage.groupBy("coverage_status").count().show(
    truncate=False
)

print("\n===== MISSING AIRLINE-MONTH OBSERVATIONS =====")

coverage.filter(
    F.col("coverage_status") != "Available"
).select(
    "airline",
    "month_start",
    "total_flights",
    "completed_flights",
    "coverage_status"
).orderBy(
    "airline", "month_start"
).show(50, truncate=False)

print("\n===== HIGHEST MONTHLY AIRLINE DELAY RATES =====")

coverage.filter(
    F.col("completed_flights") > 0
).select(
    "airline",
    "month_start",
    "completed_flights",
    "delayed_flights",
    "arrival_delay_rate_pct"
).orderBy(
    F.desc("arrival_delay_rate_pct")
).show(10, truncate=False)

print("Spark Web UI:", spark.sparkContext.uiWebUrl)
input("Press ENTER to stop Spark...")

spark.stop()