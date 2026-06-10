from __future__ import annotations

from collections import Counter
from datetime import timedelta

from .dataset import MarketRow


def build_validation_summary(rows: list[MarketRow]) -> dict[str, object]:
    if not rows:
        raise ValueError("Dataset is empty.")

    expected_step = timedelta(hours=1)
    missing_counts = Counter()
    interval_anomalies: list[dict[str, object]] = []
    values_by_field: dict[str, list[float]] = {key: [] for key in rows[0].values}

    previous = None
    for row in rows:
        if previous is not None:
            delta = row.timestamp - previous.timestamp
            if delta != expected_step:
                interval_anomalies.append(
                    {
                        "previous_timestamp": previous.timestamp.isoformat(),
                        "current_timestamp": row.timestamp.isoformat(),
                        "delta_hours": delta.total_seconds() / 3600,
                    }
                )
        previous = row

        for key, value in row.values.items():
            values_by_field[key].append(value)

    numeric_summary = {
        key: {
            "min": min(series),
            "max": max(series),
            "mean": sum(series) / len(series),
        }
        for key, series in values_by_field.items()
    }

    return {
        "row_count": len(rows),
        "start_timestamp": rows[0].timestamp.isoformat(),
        "end_timestamp": rows[-1].timestamp.isoformat(),
        "missing_value_counts": dict(missing_counts),
        "interval_anomalies": interval_anomalies,
        "numeric_summary": numeric_summary,
    }
