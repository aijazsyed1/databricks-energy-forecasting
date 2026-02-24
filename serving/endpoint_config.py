# Databricks notebook source
# COMMAND ----------
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import ResourceAlreadyExists
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput
from mlflow import MlflowClient

ENDPOINT_NAME = "energy-demand-forecast-dev"
MODEL_NAME = "energy_catalog.forecasting.demand_forecast_rf"

client = MlflowClient()
champion = client.get_model_version_by_alias(name=MODEL_NAME, alias="champion")
model_version = champion.version

w = WorkspaceClient()
config = EndpointCoreConfigInput(
    served_entities=[
        ServedEntityInput(
            entity_name=MODEL_NAME,
            entity_version=model_version,
            workload_size="Small",
            scale_to_zero_enabled=True,
        )
    ]
)

try:
    w.serving_endpoints.create_and_wait(name=ENDPOINT_NAME, config=config)
    print(f"Created endpoint {ENDPOINT_NAME} with model version {model_version}.")
except ResourceAlreadyExists:
    print(
        f"Endpoint {ENDPOINT_NAME} already exists. "
        "Update it from Databricks UI or extend this script for update_config_and_wait."
    )
