
import os
import platform
import pyspark

from flight_common import (
    create_spark,
    PROJECT_ROOT,
    RAW_DATA_PATH
)


# Initialise SparkSession
spark = create_spark("US Flight Analysis - Environment Setup")

# Initialise SparkContext
sc = spark.sparkContext


try:

    print("\n===== SYSTEM INFORMATION =====")

    print("Operating System:", platform.platform())
    print("Python Version:", platform.python_version())
    print("PySpark Version:", pyspark.__version__)
    print("Logical CPU Cores:", os.cpu_count())
    print("Project Directory:", PROJECT_ROOT)


    print("\n===== SPARK CONFIGURATION =====")

    print("Spark Version:", spark.version)
    print("Spark Master:", sc.master)
    print("Application Name:", sc.appName)
    print("Application ID:", sc.applicationId)
    print("Default Parallelism:", sc.defaultParallelism)
    print("Spark UI:", sc.uiWebUrl)
    print("Hadoop Home:", os.environ["HADOOP_HOME"])

    print(
        "Hadoop Version:",
        sc._jvm.org.apache.hadoop.util.VersionInfo.getVersion()
    )


    print("\n===== SPARK SQL CONFIGURATION =====")

    print(
        "Shuffle Partitions:",
        spark.conf.get("spark.sql.shuffle.partitions")
    )

    print(
        "Adaptive Query Execution:",
        spark.conf.get("spark.sql.adaptive.enabled")
    )


    print("\n===== FIRST SPARK SQL QUERY =====")

    spark.sql("""
        SELECT
            'Spark SQL is working' AS status,
            CURRENT_DATE() AS execution_date,
            CURRENT_TIMESTAMP() AS execution_time
    """).show(truncate=False)


    print("\n===== SPARK SQL CALCULATION =====")

    result = spark.sql("""
        SELECT
            100 AS first_value,
            200 AS second_value,
            100 + 200 AS total
    """)

    result.show()

    assert result.first()["total"] == 300


    print("\n===== DATASET AVAILABILITY =====")

    assert RAW_DATA_PATH.exists(), "Dataset not found"

    print("Dataset Path:", RAW_DATA_PATH)

    print(
        "Dataset Size (MB):",
        round(RAW_DATA_PATH.stat().st_size / (1024 ** 2), 2)
    )


    print("\n===== FINAL ENVIRONMENT VALIDATION =====")

    print("SparkSession: PASS")
    print("SparkContext: PASS")
    print("Spark SQL Query: PASS")
    print("SQL Calculation: PASS")
    print("Dataset Availability: PASS")

    print("\nEnvironment setup completed successfully.")

finally:

    spark.stop()
