# Databricks notebook source
# COMMAND ----------
import dlt
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType


@dlt.table(
    name="silver_energy_cleaned",
    comment="Validated and typed energy records",
    table_properties={"quality": "silver"},
)
@dlt.expect_or_drop("valid_load", "load_mw > 0 AND load_mw < 120000")
@dlt.expect_or_drop("valid_timestamp", "event_time IS NOT NULL")
@dlt.expect("solar_non_negative", "solar_mw >= 0 OR solar_mw IS NULL")
def silver_energy_cleaned():
    return (
        dlt.read("bronze_energy_raw")
        .withColumn("event_time", F.to_timestamp("utc_timestamp"))
        .withColumn(
            "load_mw",
            F.col("DE_load_actual_entsoe_transparency").cast(DoubleType()),
        )
        .withColumn("solar_mw", F.col("DE_solar_generation_actual").cast(DoubleType()))
        .withColumn("wind_mw", F.col("DE_wind_generation_actual").cast(DoubleType()))
        .select("event_time", "load_mw", "solar_mw", "wind_mw", "_ingested_at")
        .dropDuplicates(["event_time"])
    )

