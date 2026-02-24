# Databricks notebook source
# COMMAND ----------
import dlt
from pyspark.sql import functions as F


@dlt.table(
    name="bronze_energy_raw",
    comment="Raw OPSD energy data ingested from CSV",
    table_properties={"quality": "bronze"},
)
def bronze_energy_raw():
    source_path = spark.conf.get("source_path", "/Volumes/energy_catalog/forecasting/raw/opsd/")

    return (
        spark.read.format("csv")
        .option("header", "true")
        .option("inferSchema", "true")
        .load(source_path)
        .select(
            "utc_timestamp",
            "DE_load_actual_entsoe_transparency",
            "DE_solar_generation_actual",
            "DE_wind_generation_actual",
            F.col("_metadata.file_path").alias("_source_file"),
        )
        .withColumn("_ingested_at", F.current_timestamp())
    )

