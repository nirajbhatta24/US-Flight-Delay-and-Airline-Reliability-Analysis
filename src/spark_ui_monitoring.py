from pyspark.sql import SparkSession
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "flights_sample.csv"

# Create Spark session
spark = (
    SparkSession.builder
    .appName("US Flight Analysis 2025-2026")
    .master("local[4]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "16")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.ui.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Spark configuration
print("\n===== SPARK CONFIGURATION =====")

print("Spark Version:", spark.version)
print("Spark Master:", spark.sparkContext.master)
print("Application Name:", spark.sparkContext.appName)
print("Default Parallelism:", spark.sparkContext.defaultParallelism)
print("Spark Web UI:", spark.sparkContext.uiWebUrl)

# Load flight dataset
print("\n===== LOADING FLIGHT DATASET =====")

df = spark.read.csv(
    str(DATA_PATH),
    header=True,
    inferSchema=True
)

print("Total Records:", df.count())
print("Total Attributes:", len(df.columns))

# Register Spark SQL temporary view
df.createOrReplaceTempView("flights_raw")

print("\n===== SPARK SQL TEMPORARY VIEW =====")

spark.sql("SHOW TABLES").show(truncate=False)

# Execute Spark SQL queries
print("\n===== AIRLINE DISTRIBUTION =====")

spark.sql("""
    SELECT airline_code,
           COUNT(*) AS total_flights
    FROM flights_raw
    GROUP BY airline_code
    ORDER BY total_flights DESC
""").show()

print("\n===== SPARK WEB UI MONITORING =====")

print("Spark Web UI:", spark.sparkContext.uiWebUrl)
print("Spark application is running.")

# Keep Spark running for screenshots
input("\nPress ENTER only after taking all screenshots...")

# Stop Spark


spark.stop()