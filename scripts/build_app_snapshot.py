from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finland_afrr_price_forecasting.dataset import load_market_rows  # noqa: E402
from finland_afrr_price_forecasting.model import (  # noqa: E402
    ForecastScenario,
    scenario_to_dict,
)


LOOKBACK_HOURS = [1, 2, 24, 168]
STEP = timedelta(hours=1)


def build_target_scenarios(rows, target_field: str, recent_hours: int) -> list[dict[str, object]]:
    row_by_timestamp = {row.timestamp: row for row in rows}
    scenarios: list[dict[str, object]] = []
    start_index = max(LOOKBACK_HOURS[-1], len(rows) - recent_hours - 1)

    for index in range(start_index, len(rows) - 1):
        row = rows[index]
        target_row = row_by_timestamp.get(row.timestamp + STEP)
        if target_row is None:
            continue

        lagged_rows = {}
        valid = True
        for lookback in LOOKBACK_HOURS:
            prior_row = row_by_timestamp.get(row.timestamp - (lookback * STEP))
            if prior_row is None:
                valid = False
                break
            lagged_rows[lookback] = prior_row
        if not valid:
            continue

        scenario = ForecastScenario(
            timestamp=row.timestamp.isoformat(),
            target_field=target_field,
            current_up_price=row.values["Up"],
            current_down_price=row.values["Down"],
            sp=row.values["sp"],
            cloud_amount=row.values["cloud_amount"],
            wind_speed=row.values["wind_speed"],
            precipitation_amount=row.values["precipitation_amount"],
            pressure=row.values["pressure"],
            air_temperature=row.values["air_temperature"],
            relative_humidity=row.values["relative_humidity"],
            wind_direction=row.values["wind_direction"],
            down_cap=row.values["Down_Cap"],
            up_cap=row.values["Up_Cap"],
            is_public_holiday=row.values["is_public_holiday"],
            electricity_consumption=row.values["electricity_consumption"],
            electricity_consumption_finnish_networks=row.values["electricity_consumption_Finnish_networks"],
            electricity_consumption_forecast=row.values["electricity_consumption_forecast"],
            target_lag_1h=lagged_rows[1].values[target_field],
            target_lag_2h=lagged_rows[2].values[target_field],
            target_lag_24h=lagged_rows[24].values[target_field],
            target_lag_168h=lagged_rows[168].values[target_field],
        )
        scenarios.append(
            {
                "forecast_timestamp": target_row.timestamp.isoformat(),
                "scenario": scenario_to_dict(scenario),
                "actual_target": target_row.values[target_field],
                "naive_previous_hour": row.values[target_field],
            }
        )
    return scenarios


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT.parent.parent / ".downloads" / "finland_afrr_energy_market" / "extended_data_v2.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "app_snapshot.json",
    )
    parser.add_argument("--recent-hours", type=int, default=24 * 14)
    args = parser.parse_args()

    rows = load_market_rows(args.csv)
    payload = {
        "source_csv": str(args.csv),
        "row_count": len(rows),
        "coverage": {
            "start_timestamp": rows[0].timestamp.isoformat(),
            "end_timestamp": rows[-1].timestamp.isoformat(),
        },
        "recent_hours": args.recent_hours,
        "targets": {
            "Up": build_target_scenarios(rows, "Up", args.recent_hours),
            "Down": build_target_scenarios(rows, "Down", args.recent_hours),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote app snapshot to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
