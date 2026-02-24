# Databricks notebook source
# COMMAND ----------
import mlflow
import mlflow.sklearn
import pandas as pd
from pyspark.sql import functions as F

MODEL_NAME = "energy_catalog.forecasting.demand_forecast_rf"
MODEL_URI = f"models:/{MODEL_NAME}@champion"

SOURCE_TABLE = "energy_catalog.forecasting.silver_energy_features"
FORECAST_TABLE = "energy_catalog.forecasting.gold_demand_forecasts_model"
METRICS_TABLE = "energy_catalog.forecasting.gold_model_metrics_model"

FEATURE_COLS = [
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "roll_24h_mean",
    "roll_168h_mean",
    "roll_7d_std",
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
    "solar_mw",
    "wind_mw",
]


# COMMAND ----------
feature_df = (
    spark.table(SOURCE_TABLE)
    .select("event_time", "load_mw", *FEATURE_COLS)
    .dropna()
)

# Serverless Python UDFs can hit a 1GB sandbox memory cap.
# Score on the driver for this dev-scale dataset, then write back to Delta.
pdf = feature_df.toPandas()
if pdf.empty:
    raise ValueError("No rows available for batch inference.")

model = mlflow.sklearn.load_model(MODEL_URI)
pdf["forecast_mw"] = model.predict(pdf[FEATURE_COLS]).astype(float)

scored_pdf = pd.DataFrame(
    {
        "event_time": pdf["event_time"],
        "actual_mw": pdf["load_mw"].astype(float),
        "forecast_mw": pdf["forecast_mw"].astype(float),
    }
)

scored_df = (
    spark.createDataFrame(scored_pdf)
    .withColumn("model_name", F.lit(MODEL_NAME))
    .withColumn("model_alias", F.lit("champion"))
    .withColumn("run_ts", F.current_timestamp())
)

scored_df.write.mode("overwrite").saveAsTable(FORECAST_TABLE)

metrics_df = scored_df.select(
    F.current_date().alias("run_date"),
    F.first("model_name").alias("model_name"),
    F.first("model_alias").alias("model_alias"),
    F.avg(F.abs(F.col("actual_mw") - F.col("forecast_mw"))).alias("mae"),
    F.sqrt(F.avg(F.pow(F.col("actual_mw") - F.col("forecast_mw"), 2))).alias("rmse"),
    F.avg(
        F.when(
            F.col("actual_mw") != 0,
            F.abs((F.col("actual_mw") - F.col("forecast_mw")) / F.col("actual_mw")) * 100,
        )
    ).alias("mape"),
    F.current_timestamp().alias("run_ts"),
)

metrics_df.write.mode("overwrite").saveAsTable(METRICS_TABLE)

print(f"Wrote forecasts to {FORECAST_TABLE} and metrics to {METRICS_TABLE}.")
