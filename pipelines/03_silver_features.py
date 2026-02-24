# Databricks notebook source
# COMMAND ----------
import dlt
from pyspark.sql import functions as F
from pyspark.sql.window import Window


@dlt.table(
    name="silver_energy_features",
    comment="Lag, rolling, and calendar features",
    table_properties={"quality": "silver"},
)
def silver_energy_features():
    order_window = Window.orderBy("event_time")
    w24 = order_window.rowsBetween(-24, -1)
    w168 = order_window.rowsBetween(-168, -1)
    w7d = order_window.rowsBetween(-(7 * 24), -1)

    return (
        dlt.read("silver_energy_cleaned")
        .withColumn("lag_1h", F.lag("load_mw", 1).over(order_window))
        .withColumn("lag_24h", F.lag("load_mw", 24).over(order_window))
        .withColumn("lag_168h", F.lag("load_mw", 168).over(order_window))
        .withColumn("roll_24h_mean", F.mean("load_mw").over(w24))
        .withColumn("roll_168h_mean", F.mean("load_mw").over(w168))
        .withColumn("roll_7d_std", F.stddev("load_mw").over(w7d))
        .withColumn("hour", F.hour("event_time"))
        .withColumn("dayofweek", F.dayofweek("event_time"))
        .withColumn("month", F.month("event_time"))
        .withColumn("is_weekend", F.col("dayofweek").isin([1, 7]).cast("int"))
        .na.drop(subset=["lag_1h", "lag_24h", "lag_168h"])
    )

