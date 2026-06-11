from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from datetime import timedelta
from pathlib import Path

from .dataset import MarketRow


LOOKBACK_HOURS = [1, 2, 24, 168]
BASE_FEATURES = [
    "sp",
    "cloud_amount",
    "wind_speed",
    "precipitation_amount",
    "pressure",
    "air_temperature",
    "relative_humidity",
    "Down_Cap",
    "Up_Cap",
    "is_public_holiday",
    "electricity_consumption",
    "electricity_consumption_Finnish_networks",
    "electricity_consumption_forecast",
]


@dataclass(slots=True)
class DatasetSplit:
    feature_names: list[str]
    train_features: list[list[float]]
    train_target: list[float]
    test_features: list[list[float]]
    test_target: list[float]
    test_timestamps: list[str]
    train_naive_previous_hour: list[float]
    naive_previous_hour: list[float]
    naive_previous_day: list[float]


@dataclass(slots=True)
class RidgeModel:
    feature_names: list[str]
    means: list[float]
    scales: list[float]
    weights: list[float]
    intercept: float

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "RidgeModel":
        return cls(
            feature_names=[str(item) for item in payload["feature_names"]],
            means=[float(item) for item in payload["means"]],
            scales=[float(item) for item in payload["scales"]],
            weights=[float(item) for item in payload["weights"]],
            intercept=float(payload["intercept"]),
        )

    def predict_one(self, feature_row: list[float]) -> float:
        total = self.intercept
        for value, mean, scale, weight in zip(feature_row, self.means, self.scales, self.weights):
            total += ((value - mean) / scale) * weight
        return total

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_names": self.feature_names,
            "means": self.means,
            "scales": self.scales,
            "weights": self.weights,
            "intercept": self.intercept,
        }


@dataclass(slots=True)
class ForecastScenario:
    timestamp: str
    target_field: str
    current_up_price: float
    current_down_price: float
    sp: float
    cloud_amount: float
    wind_speed: float
    precipitation_amount: float
    pressure: float
    air_temperature: float
    relative_humidity: float
    wind_direction: float
    down_cap: float
    up_cap: float
    is_public_holiday: float
    electricity_consumption: float
    electricity_consumption_finnish_networks: float
    electricity_consumption_forecast: float
    target_lag_1h: float
    target_lag_2h: float
    target_lag_24h: float
    target_lag_168h: float


def scenario_to_dict(scenario: ForecastScenario) -> dict[str, object]:
    return asdict(scenario)


def scenario_from_dict(payload: dict[str, object]) -> ForecastScenario:
    return ForecastScenario(
        timestamp=str(payload["timestamp"]),
        target_field=str(payload["target_field"]),
        current_up_price=float(payload["current_up_price"]),
        current_down_price=float(payload["current_down_price"]),
        sp=float(payload["sp"]),
        cloud_amount=float(payload["cloud_amount"]),
        wind_speed=float(payload["wind_speed"]),
        precipitation_amount=float(payload["precipitation_amount"]),
        pressure=float(payload["pressure"]),
        air_temperature=float(payload["air_temperature"]),
        relative_humidity=float(payload["relative_humidity"]),
        wind_direction=float(payload["wind_direction"]),
        down_cap=float(payload["down_cap"]),
        up_cap=float(payload["up_cap"]),
        is_public_holiday=float(payload["is_public_holiday"]),
        electricity_consumption=float(payload["electricity_consumption"]),
        electricity_consumption_finnish_networks=float(payload["electricity_consumption_finnish_networks"]),
        electricity_consumption_forecast=float(payload["electricity_consumption_forecast"]),
        target_lag_1h=float(payload["target_lag_1h"]),
        target_lag_2h=float(payload["target_lag_2h"]),
        target_lag_24h=float(payload["target_lag_24h"]),
        target_lag_168h=float(payload["target_lag_168h"]),
    )


def build_supervised_dataset(
    rows: list[MarketRow],
    target_field: str,
    holdout_hours: int = 24 * 14,
) -> DatasetSplit:
    row_by_timestamp = {row.timestamp: row for row in rows}
    max_lookback = max(LOOKBACK_HOURS)
    feature_names = _feature_names(target_field)
    examples: list[tuple[list[float], float, str, float, float]] = []

    for row in rows:
        target_timestamp = row.timestamp + timedelta(hours=1)
        target_row = row_by_timestamp.get(target_timestamp)
        if target_row is None:
            continue

        prior_rows = {}
        valid = True
        for lookback in LOOKBACK_HOURS:
            prior_timestamp = row.timestamp - timedelta(hours=lookback)
            prior_row = row_by_timestamp.get(prior_timestamp)
            if prior_row is None:
                valid = False
                break
            prior_rows[lookback] = prior_row
        if not valid:
            continue

        feature_row = _build_feature_row(row, prior_rows, target_field)
        target_value = target_row.values[target_field]
        naive_hour = row.values[target_field]
        naive_day = prior_rows[24].values[target_field]
        examples.append((feature_row, target_value, target_timestamp.isoformat(), naive_hour, naive_day))

    if len(examples) <= holdout_hours:
        raise ValueError("Not enough examples for requested holdout window.")

    train_examples = examples[:-holdout_hours]
    test_examples = examples[-holdout_hours:]
    return DatasetSplit(
        feature_names=feature_names,
        train_features=[item[0] for item in train_examples],
        train_target=[item[1] for item in train_examples],
        test_features=[item[0] for item in test_examples],
        test_target=[item[1] for item in test_examples],
        test_timestamps=[item[2] for item in test_examples],
        train_naive_previous_hour=[item[3] for item in train_examples],
        naive_previous_hour=[item[3] for item in test_examples],
        naive_previous_day=[item[4] for item in test_examples],
    )


def train_ridge_regression(
    features: list[list[float]],
    target: list[float],
    feature_names: list[str],
    ridge_alpha: float = 8.0,
) -> RidgeModel:
    column_count = len(feature_names)
    means = []
    scales = []
    normalized: list[list[float]] = []

    for column in range(column_count):
        series = [row[column] for row in features]
        mean = sum(series) / len(series)
        variance = sum((value - mean) ** 2 for value in series) / len(series)
        scale = math.sqrt(variance) or 1.0
        means.append(mean)
        scales.append(scale)

    for row in features:
        normalized.append([(value - mean) / scale for value, mean, scale in zip(row, means, scales)])

    intercept = sum(target) / len(target)
    centered_target = [value - intercept for value in target]

    gram = [[0.0 for _ in range(column_count)] for _ in range(column_count)]
    rhs = [0.0 for _ in range(column_count)]
    for row, outcome in zip(normalized, centered_target):
        for i in range(column_count):
            rhs[i] += row[i] * outcome
            for j in range(column_count):
                gram[i][j] += row[i] * row[j]
    for i in range(column_count):
        gram[i][i] += ridge_alpha

    weights = _solve_linear_system(gram, rhs)
    return RidgeModel(
        feature_names=feature_names,
        means=means,
        scales=scales,
        weights=weights,
        intercept=intercept,
    )


def evaluate_predictions(actual: list[float], predicted: list[float]) -> dict[str, float]:
    absolute_errors = [abs(a - p) for a, p in zip(actual, predicted)]
    squared_errors = [(a - p) ** 2 for a, p in zip(actual, predicted)]
    percent_errors = [abs(a - p) / max(abs(a), 1.0) for a, p in zip(actual, predicted)]
    return {
        "mae": sum(absolute_errors) / len(absolute_errors),
        "rmse": math.sqrt(sum(squared_errors) / len(squared_errors)),
        "mape": 100.0 * sum(percent_errors) / len(percent_errors),
    }


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_feature_vector_from_scenario(scenario: ForecastScenario) -> list[float]:
    timestamp = _parse_timestamp(scenario.timestamp)
    return _build_feature_vector_from_values(
        timestamp=timestamp,
        values={
            "sp": scenario.sp,
            "Up": scenario.current_up_price,
            "Down": scenario.current_down_price,
            "cloud_amount": scenario.cloud_amount,
            "wind_speed": scenario.wind_speed,
            "precipitation_amount": scenario.precipitation_amount,
            "pressure": scenario.pressure,
            "air_temperature": scenario.air_temperature,
            "relative_humidity": scenario.relative_humidity,
            "wind_direction": scenario.wind_direction,
            "Down_Cap": scenario.down_cap,
            "Up_Cap": scenario.up_cap,
            "is_public_holiday": scenario.is_public_holiday,
            "electricity_consumption": scenario.electricity_consumption,
            "electricity_consumption_Finnish_networks": scenario.electricity_consumption_finnish_networks,
            "electricity_consumption_forecast": scenario.electricity_consumption_forecast,
        },
        target_field=scenario.target_field,
        lag_values={
            1: scenario.target_lag_1h,
            2: scenario.target_lag_2h,
            24: scenario.target_lag_24h,
            168: scenario.target_lag_168h,
        },
    )


def _feature_names(target_field: str) -> list[str]:
    names = [
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "month_sin",
        "month_cos",
        "wind_direction_sin",
        "wind_direction_cos",
    ]
    names.extend(BASE_FEATURES)
    for lookback in LOOKBACK_HOURS:
        names.append(f"{target_field.lower()}_lag_{lookback}h")
    names.extend(
        [
            "load_forecast_minus_actual",
            "finnish_network_share",
            "up_minus_down_abs",
            "up_cap_minus_down_cap",
        ]
    )
    return names


def _build_feature_row(
    row: MarketRow,
    prior_rows: dict[int, MarketRow],
    target_field: str,
) -> list[float]:
    lag_values = {lookback: prior_rows[lookback].values[target_field] for lookback in LOOKBACK_HOURS}
    return _build_feature_vector_from_values(
        timestamp=row.timestamp,
        values=row.values,
        target_field=target_field,
        lag_values=lag_values,
    )


def _build_feature_vector_from_values(
    timestamp,
    values: dict[str, float],
    target_field: str,
    lag_values: dict[int, float],
) -> list[float]:
    hour_angle = 2.0 * math.pi * (timestamp.hour / 24.0)
    weekday_angle = 2.0 * math.pi * (timestamp.weekday() / 7.0)
    month_angle = 2.0 * math.pi * ((timestamp.month - 1) / 12.0)
    wind_direction_angle = math.radians(values["wind_direction"])

    features = [
        math.sin(hour_angle),
        math.cos(hour_angle),
        math.sin(weekday_angle),
        math.cos(weekday_angle),
        math.sin(month_angle),
        math.cos(month_angle),
        math.sin(wind_direction_angle),
        math.cos(wind_direction_angle),
    ]
    features.extend(values[name] for name in BASE_FEATURES)
    for lookback in LOOKBACK_HOURS:
        features.append(lag_values[lookback])

    actual_load = values["electricity_consumption"]
    forecast_load = values["electricity_consumption_forecast"]
    finnish_networks = values["electricity_consumption_Finnish_networks"]
    down_price = values["Down"]
    up_price = values["Up"]
    features.extend(
        [
            forecast_load - actual_load,
            finnish_networks / max(actual_load, 1.0),
            abs(up_price - down_price),
            values["Up_Cap"] - values["Down_Cap"],
        ]
    )
    return features


def _parse_timestamp(value: str):
    return datetime.fromisoformat(value)


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [row[:] + [value] for row, value in zip(matrix, vector)]

    for pivot in range(size):
        best_row = max(range(pivot, size), key=lambda index: abs(augmented[index][pivot]))
        augmented[pivot], augmented[best_row] = augmented[best_row], augmented[pivot]

        pivot_value = augmented[pivot][pivot]
        if abs(pivot_value) < 1e-12:
            raise ValueError("Singular matrix encountered during ridge solve.")

        scale = 1.0 / pivot_value
        for column in range(pivot, size + 1):
            augmented[pivot][column] *= scale

        for row_index in range(size):
            if row_index == pivot:
                continue
            factor = augmented[row_index][pivot]
            if factor == 0.0:
                continue
            for column in range(pivot, size + 1):
                augmented[row_index][column] -= factor * augmented[pivot][column]

    return [augmented[row][size] for row in range(size)]
