# Databricks notebook source
# COMMAND ----------
import time

import mlflow
from mlflow import MlflowClient

EXPERIMENT_PATH = "/Shared/energy-demand-forecast"
MODEL_NAME = "energy_catalog.forecasting.demand_forecast_rf"
MODEL_ARTIFACT_PATH = "model"

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()


def get_latest_finished_run_id(experiment_path: str) -> str:
    experiment = client.get_experiment_by_name(experiment_path)
    if experiment is None:
        raise ValueError(f"Experiment not found: {experiment_path}")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        max_results=50,
        order_by=["attributes.start_time DESC"],
    )

    for run in runs:
        if run.info.status != "FINISHED":
            continue

        # Autologging sets this tag when a model artifact is logged in the run.
        if run.data.tags.get("mlflow.log-model.history"):
            return run.info.run_id

    raise ValueError(f"No FINISHED runs found in experiment: {experiment_path}")


run_id = get_latest_finished_run_id(EXPERIMENT_PATH)
model_uri = f"runs:/{run_id}/{MODEL_ARTIFACT_PATH}"

registration = mlflow.register_model(
    model_uri=model_uri,
    name=MODEL_NAME,
)

version = registration.version
for _ in range(30):
    mv = client.get_model_version(name=MODEL_NAME, version=version)
    if mv.status == "READY":
        break
    time.sleep(2)

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=version,
)

print(f"Registered {MODEL_NAME} version {version} and set alias champion.")
