from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


NUMERIC_FIELDS = [
    "Up",
    "Down",
    "sp",
    "cloud_amount",
    "wind_speed",
    "precipitation_amount",
    "pressure",
    "air_temperature",
    "relative_humidity",
    "wind_direction",
    "Down_Cap",
    "Up_Cap",
    "is_public_holiday",
    "electricity_consumption",
    "electricity_consumption_Finnish_networks",
    "electricity_consumption_forecast",
]


@dataclass(slots=True)
class MarketRow:
    timestamp: datetime
    values: dict[str, float]


def load_market_rows(csv_path: Path) -> list[MarketRow]:
    rows: list[MarketRow] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            timestamp = datetime.strptime(raw["datetime"], "%Y-%m-%d %H:%M:%S%z")
            values = {field: float(raw[field]) for field in NUMERIC_FIELDS}
            rows.append(MarketRow(timestamp=timestamp, values=values))
    return rows
