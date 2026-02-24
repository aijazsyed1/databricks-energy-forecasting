# Databricks notebook source
# COMMAND ----------
import dlt
from pyspark.sql import functions as F


@dlt.table(
    name="gold_demand_forecasts",
    comment="Baseline 24-hour-ahead demand forecast with actuals",
    table_properties={"quality": "gold"},
)
def gold_demand_forecasts():
    features = dlt.read("silver_energy_features")

    # Baseline forecast for pipeline validation: use previous 24h load as next 24h forecast proxy.
    return (
        features.select(
            F.col("event_time"),
            F.col("load_mw").alias("actual_mw"),
            F.col("lag_24h").alias("forecast_mw"),
            F.current_timestamp().alias("run_ts"),
        )
        .where(F.col("forecast_mw").isNotNull())
    )


@dlt.table(
    name="gold_model_metrics",
    comment="Batch model metrics from baseline forecast",
    table_properties={"quality": "gold"},
)
def gold_model_metrics():
    forecasts = dlt.read("gold_demand_forecasts")

    return forecasts.select(
        F.current_date().alias("run_date"),
        F.avg(F.abs(F.col("actual_mw") - F.col("forecast_mw"))).alias("mae"),
        F.sqrt(F.avg(F.pow(F.col("actual_mw") - F.col("forecast_mw"), 2))).alias("rmse"),
        F.avg(
            F.when(
                F.col("actual_mw") != 0,
                F.abs((F.col("actual_mw") - F.col("forecast_mw")) / F.col("actual_mw")) * 100,
            )
        ).alias("mape"),
    )

