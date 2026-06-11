# Data Notes

- Source dataset: `salehjunior/finland-afrr-energy-market-and-weather-data`
- Kaggle file: `extended_data_v2.csv`
- License: MIT
- Download location used by the scripts in this workspace:
  - `C:\Users\USER\Documents\Energy Kaggle Agent\.downloads\finland_afrr_energy_market\extended_data_v2.csv`
- Project artifacts generated from the raw CSV:
  - `artifacts/validation_summary.json`
  - `artifacts/baseline_metrics.json`
  - `artifacts/app_snapshot.json`

The raw Kaggle CSV is kept in `.downloads` so the git project can stay small. Re-run the scripts after refreshing the downloaded file.

`artifacts/app_snapshot.json` is the deployment-safe subset used by the Streamlit app, so hosted environments do not need Kaggle credentials or the raw CSV at runtime.

The project also stores the Kaggle metadata JSON in this folder so the dataset description and license travel with the repository.
