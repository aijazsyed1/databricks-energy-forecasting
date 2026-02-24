# Energy Demand Forecasting on Databricks (Dev)

End-to-end dev pipeline using Databricks Asset Bundles:
- DLT Medallion pipeline (Bronze/Silver/Gold)
- Model training + MLflow
- Model registration to Unity Catalog
- Batch inference using champion alias

## Prerequisites
1. Databricks CLI installed (`databricks` command available).
2. Databricks workspace and PAT token.
3. Unity Catalog objects:
   - Catalog: `energy_catalog`
   - Schema: `forecasting`
   - Volume: `energy_catalog.forecasting.raw`
4. Dataset uploaded to:
   - `/Volumes/energy_catalog/forecasting/raw/opsd/time_series_60min_singleindex.csv`

## Configure Local Session
From repo root:

```powershell
cd C:\Users\aijaz\projects\databricks-energy-forecasting
$env:DATABRICKS_HOST="https://dbc-78a2ffd3-33c2.cloud.databricks.com"
$env:DATABRICKS_TOKEN="<YOUR_PAT>"
```

## Run Dev End-to-End
```powershell
databricks bundle validate
databricks bundle deploy --target dev
databricks bundle run energy_forecast_job --target dev
```

Workflow task order:
1. `run_dlt_pipeline`
2. `train_baseline_model` (`ml/01_train_lgbm.py`)
3. `register_model` (`ml/02_register_model.py`)
4. `batch_inference` (`ml/03_batch_inference.py`)

## Verify Outputs
```sql
SELECT COUNT(*) FROM energy_catalog.forecasting.bronze_energy_raw;
SELECT COUNT(*) FROM energy_catalog.forecasting.silver_energy_cleaned;
SELECT COUNT(*) FROM energy_catalog.forecasting.silver_energy_features;
SELECT COUNT(*) FROM energy_catalog.forecasting.gold_demand_forecasts;
SELECT * FROM energy_catalog.forecasting.gold_model_metrics ORDER BY run_date DESC LIMIT 5;

SELECT COUNT(*) FROM energy_catalog.forecasting.gold_demand_forecasts_model;
SELECT * FROM energy_catalog.forecasting.gold_model_metrics_model ORDER BY run_ts DESC LIMIT 5;
```

Model alias check:
```python
from mlflow import MlflowClient
c = MlflowClient()
print(c.get_model_version_by_alias("energy_catalog.forecasting.demand_forecast_rf", "champion"))
```

## Optional: Serving Endpoint
Run `serving/endpoint_config.py` in Databricks to create:
- `energy-demand-forecast-dev`

## Security
1. Never commit PAT tokens.
2. Rotate tokens if exposed.
