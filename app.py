from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finland_afrr_price_forecasting.model import (  # noqa: E402
    RidgeModel,
    build_feature_vector_from_scenario,
    scenario_from_dict,
)


ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "baseline_metrics.json"
SNAPSHOT_PATH = PROJECT_ROOT / "artifacts" / "app_snapshot.json"


@st.cache_data(show_spinner=False)
def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float) -> str:
    return f"{value:,.2f}"


def main() -> None:
    st.set_page_config(
        page_title="Finland aFRR Price Forecaster",
        page_icon="⚡",
        layout="wide",
    )
    st.title("Finland aFRR Price Forecaster")
    st.caption("Interactive next-hour reserve-price scenario analysis using the tuned pure-Python ridge baseline.")

    if not ARTIFACT_PATH.exists():
        st.error("Baseline artifact is missing. Run `python scripts/train_baseline.py` first.")
        st.stop()
    if not SNAPSHOT_PATH.exists():
        st.error("Snapshot artifact is missing. Run `python scripts/build_app_snapshot.py` first.")
        st.stop()

    metrics = load_json(ARTIFACT_PATH)
    snapshot = load_json(SNAPSHOT_PATH)

    target = st.sidebar.selectbox("Target", options=["Up", "Down"], index=0)
    target_metrics = metrics["targets"][target]
    target_rows = snapshot["targets"][target]
    selected_row = st.sidebar.selectbox(
        "Reference hour",
        options=target_rows,
        index=len(target_rows) - 1,
        format_func=lambda row: row["forecast_timestamp"],
    )

    base_scenario = scenario_from_dict(selected_row["scenario"])
    model = RidgeModel.from_dict(target_metrics["model"])

    st.sidebar.header("Scenario Controls")
    current_up_price = st.sidebar.number_input("Current Up price", value=float(base_scenario.current_up_price), step=1.0)
    current_down_price = st.sidebar.number_input("Current Down price", value=float(base_scenario.current_down_price), step=1.0)
    spot_price = st.sidebar.number_input("Spot price", value=float(base_scenario.sp), step=1.0)
    up_cap = st.sidebar.number_input("Up capacity", value=float(base_scenario.up_cap), step=1.0)
    down_cap = st.sidebar.number_input("Down capacity", value=float(base_scenario.down_cap), step=1.0)
    load_actual = st.sidebar.number_input("Electricity consumption", value=float(base_scenario.electricity_consumption), step=100.0)
    load_forecast = st.sidebar.number_input("Consumption forecast", value=float(base_scenario.electricity_consumption_forecast), step=100.0)
    load_networks = st.sidebar.number_input(
        "Finnish networks consumption",
        value=float(base_scenario.electricity_consumption_finnish_networks),
        step=1000.0,
    )
    wind_speed = st.sidebar.number_input("Wind speed", value=float(base_scenario.wind_speed), step=0.5)
    cloud_amount = st.sidebar.number_input("Cloud amount", value=float(base_scenario.cloud_amount), step=0.1)
    precipitation = st.sidebar.number_input("Precipitation", value=float(base_scenario.precipitation_amount), step=0.1)
    pressure = st.sidebar.number_input("Pressure", value=float(base_scenario.pressure), step=1.0)
    temperature = st.sidebar.number_input("Air temperature", value=float(base_scenario.air_temperature), step=0.5)
    humidity = st.sidebar.number_input("Relative humidity", value=float(base_scenario.relative_humidity), step=1.0)
    wind_direction = st.sidebar.number_input("Wind direction", value=float(base_scenario.wind_direction), step=5.0)
    is_public_holiday = st.sidebar.selectbox(
        "Public holiday flag",
        options=[0.0, 1.0],
        index=1 if float(base_scenario.is_public_holiday) >= 0.5 else 0,
        format_func=lambda value: "Yes" if value >= 0.5 else "No",
    )
    lag_1h = st.sidebar.number_input("Target lag 1h", value=float(base_scenario.target_lag_1h), step=1.0)
    lag_2h = st.sidebar.number_input("Target lag 2h", value=float(base_scenario.target_lag_2h), step=1.0)
    lag_24h = st.sidebar.number_input("Target lag 24h", value=float(base_scenario.target_lag_24h), step=1.0)
    lag_168h = st.sidebar.number_input("Target lag 168h", value=float(base_scenario.target_lag_168h), step=1.0)

    scenario = scenario_from_dict(
        {
            **selected_row["scenario"],
            "current_up_price": current_up_price,
            "current_down_price": current_down_price,
            "sp": spot_price,
            "up_cap": up_cap,
            "down_cap": down_cap,
            "electricity_consumption": load_actual,
            "electricity_consumption_forecast": load_forecast,
            "electricity_consumption_finnish_networks": load_networks,
            "wind_speed": wind_speed,
            "cloud_amount": cloud_amount,
            "precipitation_amount": precipitation,
            "pressure": pressure,
            "air_temperature": temperature,
            "relative_humidity": humidity,
            "wind_direction": wind_direction,
            "is_public_holiday": is_public_holiday,
            "target_lag_1h": lag_1h,
            "target_lag_2h": lag_2h,
            "target_lag_24h": lag_24h,
            "target_lag_168h": lag_168h,
        }
    )

    prediction = model.predict_one(build_feature_vector_from_scenario(scenario))
    actual_target = float(selected_row["actual_target"])
    naive_previous_hour = float(selected_row["naive_previous_hour"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted next-hour price", fmt(prediction))
    c2.metric("Actual next-hour price", fmt(actual_target))
    c3.metric("Delta vs actual", fmt(prediction - actual_target))
    c4.metric("Delta vs naive 1h", fmt(prediction - naive_previous_hour))

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Holdout MAE", fmt(float(target_metrics["ridge_metrics"]["mae"])))
    d2.metric("Holdout RMSE", fmt(float(target_metrics["ridge_metrics"]["rmse"])))
    d3.metric("Naive 1h MAE", fmt(float(target_metrics["naive_previous_hour_metrics"]["mae"])))
    d4.metric("Candidates swept", str(target_metrics["benchmark_candidate_count"]))

    st.subheader("Scenario Summary")
    st.write(
        {
            "target": target,
            "forecast_timestamp": selected_row["forecast_timestamp"],
            "selected_training_mode": target_metrics["selected_training_mode"],
            "selected_ridge_alpha": target_metrics["selected_ridge_alpha"],
            "selected_train_history_hours": target_metrics["selected_train_history_hours"],
            "dataset_coverage": snapshot["coverage"],
        }
    )

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Editable Inputs")
        st.dataframe(
            [
                {"field": "current_up_price", "value": current_up_price},
                {"field": "current_down_price", "value": current_down_price},
                {"field": "spot_price", "value": spot_price},
                {"field": "up_cap", "value": up_cap},
                {"field": "down_cap", "value": down_cap},
                {"field": "electricity_consumption", "value": load_actual},
                {"field": "electricity_consumption_forecast", "value": load_forecast},
                {"field": "electricity_consumption_finnish_networks", "value": load_networks},
                {"field": "wind_speed", "value": wind_speed},
                {"field": "cloud_amount", "value": cloud_amount},
                {"field": "precipitation_amount", "value": precipitation},
                {"field": "pressure", "value": pressure},
                {"field": "air_temperature", "value": temperature},
                {"field": "relative_humidity", "value": humidity},
                {"field": "wind_direction", "value": wind_direction},
                {"field": "target_lag_1h", "value": lag_1h},
                {"field": "target_lag_2h", "value": lag_2h},
                {"field": "target_lag_24h", "value": lag_24h},
                {"field": "target_lag_168h", "value": lag_168h},
            ],
            use_container_width=True,
            hide_index=True,
        )
    with right:
        st.subheader("Top Benchmark Candidates")
        st.dataframe(target_metrics["benchmark_top_candidates"], use_container_width=True, hide_index=True)

    st.subheader("Deployment Notes")
    st.markdown(
        "- Run locally with `streamlit run app.py`.\n"
        "- The app depends on `artifacts/baseline_metrics.json` and `artifacts/app_snapshot.json`.\n"
        "- Hosted deployments can use the committed snapshot artifact without Kaggle credentials or the raw CSV."
    )


if __name__ == "__main__":
    main()
