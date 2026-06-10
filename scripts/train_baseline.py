from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finland_afrr_price_forecasting.dataset import load_market_rows
from finland_afrr_price_forecasting.model import (
    build_supervised_dataset,
    evaluate_predictions,
    save_json,
    train_ridge_regression,
)


def train_target(rows, target_field: str) -> dict[str, object]:
    split = build_supervised_dataset(rows, target_field=target_field)
    direct_model = train_ridge_regression(
        features=split.train_features,
        target=split.train_target,
        feature_names=split.feature_names,
    )
    direct_predictions = [direct_model.predict_one(row) for row in split.test_features]
    direct_metrics = evaluate_predictions(split.test_target, direct_predictions)

    residual_target = [
        actual - naive for actual, naive in zip(split.train_target, split.train_naive_previous_hour)
    ]
    residual_model = train_ridge_regression(
        features=split.train_features,
        target=residual_target,
        feature_names=split.feature_names,
    )
    residual_predictions = [residual_model.predict_one(row) for row in split.test_features]
    blended_predictions = [
        naive + delta for naive, delta in zip(split.naive_previous_hour, residual_predictions)
    ]
    blended_metrics = evaluate_predictions(split.test_target, blended_predictions)

    if blended_metrics["mae"] < direct_metrics["mae"]:
        selected_mode = "residual_over_previous_hour"
        model = residual_model
        predictions = blended_predictions
        ridge_metrics = blended_metrics
    else:
        selected_mode = "direct_target"
        model = direct_model
        predictions = direct_predictions
        ridge_metrics = direct_metrics

    naive_hour_metrics = evaluate_predictions(split.test_target, split.naive_previous_hour)
    naive_day_metrics = evaluate_predictions(split.test_target, split.naive_previous_day)

    sample_predictions = []
    for timestamp, actual, predicted, naive_hour in zip(
        split.test_timestamps[-12:],
        split.test_target[-12:],
        predictions[-12:],
        split.naive_previous_hour[-12:],
    ):
        sample_predictions.append(
            {
                "timestamp": timestamp,
                "actual": actual,
                "ridge_prediction": predicted,
                "naive_previous_hour": naive_hour,
            }
        )

    return {
        "target": target_field,
        "holdout_hours": len(split.test_target),
        "selected_training_mode": selected_mode,
        "direct_ridge_metrics": direct_metrics,
        "residual_ridge_metrics": blended_metrics,
        "ridge_metrics": ridge_metrics,
        "naive_previous_hour_metrics": naive_hour_metrics,
        "naive_previous_day_metrics": naive_day_metrics,
        "sample_predictions": sample_predictions,
        "model": model.to_dict(),
    }


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT.parent.parent / ".downloads" / "finland_afrr_energy_market" / "extended_data_v2.csv"
    rows = load_market_rows(csv_path)

    results = {
        "dataset": str(csv_path),
        "targets": {
            "Up": train_target(rows, "Up"),
            "Down": train_target(rows, "Down"),
        },
    }

    save_json(PROJECT_ROOT / "artifacts" / "baseline_metrics.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
