# Databricks notebook source
# COMMAND ----------
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import numpy as np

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

TARGET_COL = "load_mw"
SOURCE_TABLE = "energy_catalog.forecasting.silver_energy_features"


# COMMAND ----------
def load_training_pdf() -> pd.DataFrame:
    df = spark.table(SOURCE_TABLE).orderBy("event_time")
    pdf = df.select(*FEATURE_COLS, TARGET_COL).dropna().toPandas()
    if pdf.empty:
        raise ValueError("No rows available in silver_energy_features for training.")
    return pdf


# COMMAND ----------
pdf = load_training_pdf()
X = pdf[FEATURE_COLS]
y = pdf[TARGET_COL]

mlflow.set_experiment("/Shared/energy-demand-forecast")

with mlflow.start_run(run_name="rf_baseline_v1"):
    mlflow.sklearn.autolog(log_models=True)

    tss = TimeSeriesSplit(n_splits=5)
    maes = []
    rmses = []

    for fold, (train_idx, val_idx) in enumerate(tss.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        fold_mae = mean_absolute_error(y_val, preds)
        fold_rmse = np.sqrt(mean_squared_error(y_val, preds))

        maes.append(fold_mae)
        rmses.append(fold_rmse)

        mlflow.log_metric(f"fold_{fold}_mae", fold_mae)
        mlflow.log_metric(f"fold_{fold}_rmse", fold_rmse)

    mlflow.log_metric("cv_mae_mean", float(np.mean(maes)))
    mlflow.log_metric("cv_mae_std", float(np.std(maes)))
    mlflow.log_metric("cv_rmse_mean", float(np.mean(rmses)))
    mlflow.log_metric("cv_rmse_std", float(np.std(rmses)))

    importances = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    local_path = "/tmp/feature_importance.csv"
    importances.to_csv(local_path, index=False)
    mlflow.log_artifact(local_path)
