
import json

from pyspark.sql.types import StructType

from flight_common import PROCESSED_DATA_PATH


# Processed dataset paths

ANALYTICAL_CSV_PATH = (
    PROCESSED_DATA_PATH / "flights_analytical.csv"
)

ANALYTICAL_SCHEMA_PATH = (
    PROCESSED_DATA_PATH / "flights_analytical_schema.json"
)


# Read CSV using an explicit schema

def read_analytical_csv(spark, path, schema):

    return (
        spark.read
        .schema(schema)
        .option("header", "true")
        .option("enforceSchema", "false")
        .option("dateFormat", "yyyy-MM-dd")
        .option("nullValue", "")
        .option("ignoreLeadingWhiteSpace", "false")
        .option("ignoreTrailingWhiteSpace", "false")
        .option("mode", "FAILFAST")
        .csv(path.as_uri())
    )


# Load the saved analytical dataset

def load_analytical_data(spark):

    if not ANALYTICAL_CSV_PATH.exists():

        raise FileNotFoundError(
            "Analytical CSV file not found"
        )

    if not ANALYTICAL_SCHEMA_PATH.exists():

        raise FileNotFoundError(
            "Analytical schema file not found"
        )

    with open(
        ANALYTICAL_SCHEMA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        schema = StructType.fromJson(
            json.load(file)
        )

    return read_analytical_csv(
        spark,
        ANALYTICAL_CSV_PATH,
        schema
    )


# Register processed dataset for Spark SQL

def register_processed_view(spark):

    df = load_analytical_data(spark)

    df.createOrReplaceTempView(
        "flights_analytical"
    )

    return df
