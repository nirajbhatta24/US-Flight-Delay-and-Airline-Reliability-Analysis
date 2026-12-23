
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession

from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    DateType
)


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "flights_sample.csv"
)

PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"

RESULTS_PATH = PROJECT_ROOT / "results"


# ==========================================
# WINDOWS HADOOP CONFIGURATION
# ==========================================

os.environ["HADOOP_HOME"] = r"C:\hadoop"

os.environ["PATH"] = (
    r"C:\hadoop\bin" + os.pathsep + os.environ["PATH"]
)

os.environ["PYSPARK_PYTHON"] = sys.executable


# ==========================================
# SPARK SESSION
# ==========================================

def create_spark(app_name):

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.adaptive.enabled", "true")
        .config(
            "spark.driver.extraJavaOptions",
            "-Djava.library.path=C:/hadoop/bin"
        )
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


#
# ORIGINAL FLIGHT DATASET SCHEMA
# 
FLIGHT_SCHEMA = StructType([

    StructField("flight_date", DateType(), True),
    StructField("year", IntegerType(), True),
    StructField("month", IntegerType(), True),
    StructField("day_of_week", IntegerType(), True),

    StructField("airline_code", StringType(), True),
    StructField("airline", StringType(), True),
    StructField("tail_number", StringType(), True),
    StructField("flight_number", IntegerType(), True),

    StructField("origin", StringType(), True),
    StructField("origin_city", StringType(), True),
    StructField("origin_state", StringType(), True),

    StructField("dest", StringType(), True),
    StructField("dest_city", StringType(), True),
    StructField("dest_state", StringType(), True),

    StructField("sched_dep_time", IntegerType(), True),
    StructField("dep_time", IntegerType(), True),
    StructField("dep_delay", IntegerType(), True),
    StructField("dep_del15", IntegerType(), True),

    StructField("dep_time_block", StringType(), True),

    StructField("taxi_out", IntegerType(), True),
    StructField("wheels_off", IntegerType(), True),
    StructField("wheels_on", IntegerType(), True),
    StructField("taxi_in", IntegerType(), True),

    StructField("sched_arr_time", IntegerType(), True),
    StructField("arr_time", IntegerType(), True),
    StructField("arr_delay", IntegerType(), True),
    StructField("arr_del15", IntegerType(), True),

    StructField("cancelled", IntegerType(), True),

    StructField("cancellation_code", StringType(), True),
    StructField("cancellation_reason", StringType(), True),

    StructField("diverted", IntegerType(), True),

    StructField("sched_elapsed_time", IntegerType(), True),
    StructField("actual_elapsed_time", IntegerType(), True),
    StructField("air_time", IntegerType(), True),
    StructField("distance", IntegerType(), True),

    StructField("carrier_delay", IntegerType(), True),
    StructField("weather_delay", IntegerType(), True),
    StructField("nas_delay", IntegerType(), True),
    StructField("security_delay", IntegerType(), True),
    StructField("late_aircraft_delay", IntegerType(), True)

])



# RAW DATASET LOADING

def load_raw_data(spark):

    assert RAW_DATA_PATH.exists(), "Raw dataset not found"

    df = (
        spark.read
        .schema(FLIGHT_SCHEMA)
        .option("header", "true")
        .option("enforceSchema", "false")
        .option("dateFormat", "yyyy-MM-dd")
        .option("mode", "FAILFAST")
        .csv(RAW_DATA_PATH.as_uri())
    )

    return df

# SPARK SQL TEMPORARY VIEW

def register_raw_view(spark):

    df = load_raw_data(spark)

    df.createOrReplaceTempView("flights_raw")

    return df
