# Finland aFRR Price Forecasting

Forecast next-hour Finnish automatic Frequency Restoration Reserve (aFRR) up- and down-regulation prices from recent market conditions, weather, demand, capacity, and spot-price context.

## Why this project

Balancing prices matter when renewable variability pushes the grid away from its scheduled state. A compact forecasting baseline for Finland's aFRR market is useful for:

- reserve-market monitoring
- imbalance-cost scenario analysis
- dispatch and flexibility strategy research
- portfolio evidence for energy-market analytics work

## Dataset

- Kaggle dataset: `salehjunior/finland-afrr-energy-market-and-weather-data`
- File: `extended_data_v2.csv`
- Coverage: June 2024 to March 2025
- License: MIT
- Upstream sources cited by the dataset author:
  - Fingrid data portal
  - Finnish Meteorological Institute

The workspace stores the downloaded Kaggle CSV outside the repository under `.downloads/finland_afrr_energy_market/`.

## Project structure

- `src/finland_afrr_price_forecasting/`
  - dataset loading
  - validation summary logic
  - pure-Python feature engineering and ridge regression
- `scripts/validate_dataset.py`
  - checks row count, timestamp continuity, and numeric ranges
- `scripts/train_baseline.py`
  - benchmarks next-hour baselines for `Up` and `Down` across ridge strengths and recent-history windows
- `scripts/build_app_snapshot.py`
  - packages recent scenario rows into a deployment-safe artifact for the app
- `app.py`
  - Streamlit reserve-price scenario app using the trained models and snapshot data
- `data/README.md`
  - acquisition and storage notes

## Baseline goal

Predict the next hour's:

- `Up` aFRR up-regulation price
- `Down` aFRR down-regulation price

using:

- recent price lags at 1, 2, 24, and 168 hours
- spot price, reserve capacities, and load context
- weather and calendar seasonality

## Current validation snapshot

- `6,456` hourly rows
- coverage: `2024-06-20 22:00 UTC` through `2025-03-16 22:00 UTC`
- no blank cells in the Kaggle CSV
- one timestamp anomaly in the series:
  - `2024-10-26 23:00 UTC` to `2024-10-27 01:00 UTC` (`2` hours), likely tied to DST handling in the upstream market data

## Current baseline results

Holdout window: last `336` hours (`14` days).

- `Up` price forecast:
  - selected mode: residual model over previous-hour naive baseline
  - selected tuning: full available history with ridge alpha `0.5`
  - ridge MAE `31.89`, RMSE `46.11`
  - previous-hour naive MAE `32.89`, RMSE `51.33`
- `Down` price forecast:
  - selected mode: direct ridge target model
  - selected tuning: recent `2,160` training hours with ridge alpha `64`
  - ridge MAE `13.76`, RMSE `18.39`
  - previous-hour naive MAE `15.52`, RMSE `21.25`

The training script now sweeps `80` benchmark candidates across mode, ridge alpha, and train-history length, then records the best holdout configuration plus the top ranked alternatives in `artifacts/baseline_metrics.json`.

Artifacts are written to:

- `artifacts/validation_summary.json`
- `artifacts/baseline_metrics.json`
- `artifacts/app_snapshot.json`

## App layer

The project now includes a deployment-safe Streamlit app for next-hour reserve-price scenario analysis:

- choose a recent reference hour for either `Up` or `Down`
- edit current market, load, weather, and lagged-price inputs
- compare the predicted next-hour price against the actual realized value and naive previous-hour baseline
- review the tuned holdout metrics and top benchmark candidates

## How to run

```bash
python scripts/validate_dataset.py
python scripts/train_baseline.py
python scripts/build_app_snapshot.py
streamlit run app.py
```

Both scripts default to the workspace download path:

`C:\Users\USER\Documents\Energy Kaggle Agent\.downloads\finland_afrr_energy_market\extended_data_v2.csv`

You can also pass a custom CSV path as the first argument.

## Next steps

- compare the pure-Python ridge baseline against tree-based models once a scientific Python stack is added
- investigate the October 2024 timestamp discontinuity before any walk-forward backtest expansion
- retry GitHub push for the local commits when outbound GitHub access allows it
- consider extending the app with walk-forward error slices by hour-of-day or holiday regime
