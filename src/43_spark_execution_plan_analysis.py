
import json

from io import StringIO
from contextlib import redirect_stdout

from flight_common import (
    create_spark,
    PROJECT_ROOT
)

from flight_storage import register_processed_view

spark = create_spark(
    "US Flight Analysis - Execution Plan and DAG"
)

sc = spark.sparkContext

RESULTS_DIR = PROJECT_ROOT / "results"

try:

    # 1. Register processed flight dataset

    register_processed_view(spark)

    # 2. Display Spark configuration

    print("\n===== SPARK EXECUTION CONFIGURATION =====")

    print("Spark Version:", spark.version)
    print("Spark Master:", sc.master)
    print("Application ID:", sc.applicationId)

    print(
        "Default Parallelism:",
        sc.defaultParallelism
    )

    print(
        "Shuffle Partitions:",
        spark.conf.get(
            "spark.sql.shuffle.partitions"
        )
    )

    print(
        "Adaptive Query Execution:",
        spark.conf.get(
            "spark.sql.adaptive.enabled"
        )
    )

    print(
        "AQE Partition Coalescing:",
        spark.conf.get(
            "spark.sql.adaptive.coalescePartitions.enabled"
        )
    )

    print("Spark Web UI:", sc.uiWebUrl)

    # 3. Define representative analytical query

    query = """
        SELECT
            route_id,
            origin,
            dest,

            COUNT(*) AS eligible_flights,

            SUM(arrival_delayed_flag)
                AS delayed_flights,

            ROUND(
                AVG(arrival_delayed_flag) * 100,
                4
            ) AS delay_rate_pct,

            ROUND(
                AVG(arr_delay),
                4
            ) AS mean_arrival_delay

        FROM flights_analytical

        WHERE arrival_eligible_flag = 1

        GROUP BY
            route_id,
            origin,
            dest

        HAVING COUNT(*) >= 50

        ORDER BY
            delay_rate_pct DESC,
            route_id ASC
    """

    print("\n===== ANALYTICAL SQL QUERY =====")
    print(query)

    # 4. Construct lazy DataFrame

    route_analysis = spark.sql(query)

    # 5. Capture extended execution plan

    print("\n===== EXTENDED EXECUTION PLAN =====")

    extended_buffer = StringIO()

    with redirect_stdout(extended_buffer):

        route_analysis.explain(
            mode="extended"
        )

    extended_plan = extended_buffer.getvalue()

    print(extended_plan)

    # 6. Capture initial physical plan

    print("\n===== INITIAL PHYSICAL EXECUTION PLAN =====")

    initial_buffer = StringIO()

    with redirect_stdout(initial_buffer):

        route_analysis.explain(
            mode="formatted"
        )

    initial_plan = initial_buffer.getvalue()

    print(initial_plan)

    # 7. Execute the analytical workload

    sc.setJobGroup(
        "route_execution_analysis",
        "Flight Route Reliability Aggregation"
    )

    route_results = route_analysis.collect()

    # 8. Display analytical results

    print("\n===== ROUTE RELIABILITY QUERY RESULTS =====")

    print(
        "Supported Routes:",
        len(route_results)
    )

    print(
        "Covered Eligible Flights:",
        sum(
            row["eligible_flights"]
            for row in route_results
        )
    )

    print("\nTop 10 Routes by Delay Rate:\n")

    print(
        f"{'Route':<15}"
        f"{'Flights':>10}"
        f"{'Delayed':>10}"
        f"{'Delay Rate %':>15}"
        f"{'Mean Delay':>15}"
    )

    print("-" * 65)

    for row in route_results[:10]:

        print(
            f"{row['route_id']:<15}"
            f"{row['eligible_flights']:>10}"
            f"{row['delayed_flights']:>10}"
            f"{row['delay_rate_pct']:>15.4f}"
            f"{row['mean_arrival_delay']:>15.4f}"
        )

    # 9. Capture final physical execution plan

    print("\n===== FINAL ADAPTIVE EXECUTION PLAN =====")

    final_buffer = StringIO()

    with redirect_stdout(final_buffer):

        route_analysis.explain(
            mode="formatted"
        )

    final_plan = final_buffer.getvalue()

    print(final_plan)

    # 10. Inspect execution plan operators

    print("\n===== EXECUTION PLAN OPERATOR ANALYSIS =====")

    operators = [
        "Scan csv",
        "Filter",
        "Project",
        "HashAggregate",
        "Exchange",
        "Sort",
        "AdaptiveSparkPlan",
        "AQEShuffleRead",
        "ShuffleQueryStage"
    ]

    operator_results = {}

    for operator in operators:

        initial_occurrences = initial_plan.count(
            operator
        )

        final_occurrences = final_plan.count(
            operator
        )

        operator_results[operator] = {
            "initial_plan_text_occurrences":
                initial_occurrences,

            "final_plan_text_occurrences":
                final_occurrences
        }

        print(
            f"{operator:<25}"
            f"Initial: {initial_occurrences:<5}"
            f"Final: {final_occurrences}"
        )

    # 11. Save execution plans

    plans = {
        "spark_extended_execution_plan.txt":
            extended_plan,

        "spark_initial_physical_plan.txt":
            initial_plan,

        "spark_final_adaptive_plan.txt":
            final_plan
    }

    for filename, content in plans.items():

        with open(
            RESULTS_DIR / filename,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(content)

    # 12. Save computational configuration

    output = {
        "spark_version": spark.version,
        "spark_master": sc.master,
        "default_parallelism": sc.defaultParallelism,

        "shuffle_partitions": int(
            spark.conf.get(
                "spark.sql.shuffle.partitions"
            )
        ),

        "adaptive_query_execution": (
            spark.conf.get(
                "spark.sql.adaptive.enabled"
            ) == "true"
        ),

        "query": query.strip(),

        "supported_routes": len(route_results),

        "covered_eligible_flights": sum(
            row["eligible_flights"]
            for row in route_results
        ),

        "plan_operator_occurrences":
            operator_results,

        "top_routes": [
            row.asDict()
            for row in route_results[:10]
        ]
    }

    output_path = (
        RESULTS_DIR /
        "spark_execution_plan_analysis.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=4)

    print("\n===== SAVED EXECUTION PLAN RESULTS =====")

    print("Results Path:", output_path)

    for filename in plans:
        print("Execution Plan:", RESULTS_DIR / filename)

    # 13. Keep Spark Web UI available

    print("\n===== SPARK WEB UI =====")

    print("Open in browser:", sc.uiWebUrl)

    input(
        "\nPress Enter after capturing "
        "all Spark Web UI screenshots..."
    )

finally:

    spark.catalog.clearCache()
    spark.stop()
