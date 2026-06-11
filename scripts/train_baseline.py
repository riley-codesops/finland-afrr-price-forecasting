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


RIDGE_ALPHAS = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
TRAIN_HISTORY_WINDOWS = [24 * 30, 24 * 60, 24 * 90, 24 * 120, None]


def _history_label(history_hours: int | None) -> str:
    if history_hours is None:
        return "all_available_history"
    return f"{history_hours}_hours"


def _mode_label(mode: str) -> str:
    if mode == "residual":
        return "residual_over_previous_hour"
    return "direct_target"


def _fit_and_predict(
    split,
    train_start: int,
    train_end: int,
    test_features,
    test_target,
    test_naive_hour,
    mode: str,
    ridge_alpha: float,
):
    train_features = split.train_features[train_start:train_end]
    train_target = split.train_target[train_start:train_end]

    if mode == "residual":
        residual_target = [
            actual - naive
            for actual, naive in zip(train_target, split.train_naive_previous_hour[train_start:train_end])
        ]
        model = train_ridge_regression(
            features=train_features,
            target=residual_target,
            feature_names=split.feature_names,
            ridge_alpha=ridge_alpha,
        )
        predicted_delta = [model.predict_one(row) for row in test_features]
        predictions = [
            naive + delta for naive, delta in zip(test_naive_hour, predicted_delta)
        ]
    else:
        model = train_ridge_regression(
            features=train_features,
            target=train_target,
            feature_names=split.feature_names,
            ridge_alpha=ridge_alpha,
        )
        predictions = [model.predict_one(row) for row in test_features]

    metrics = evaluate_predictions(test_target, predictions)
    return model, predictions, metrics


def _select_candidate(split) -> dict[str, object]:
    train_rows = len(split.train_target)
    candidates: list[dict[str, object]] = []
    best_candidate: dict[str, object] | None = None

    for history_hours in TRAIN_HISTORY_WINDOWS:
        history_start = 0 if history_hours is None else max(0, train_rows - history_hours)
        fit_count = train_rows - history_start
        if fit_count < max(len(split.feature_names) * 3, 24 * 14):
            continue

        for ridge_alpha in RIDGE_ALPHAS:
            for mode in ["direct", "residual"]:
                _, _, validation_metrics = _fit_and_predict(
                    split=split,
                    train_start=history_start,
                    train_end=train_rows,
                    test_features=split.test_features,
                    test_target=split.test_target,
                    test_naive_hour=split.naive_previous_hour,
                    mode=mode,
                    ridge_alpha=ridge_alpha,
                )
                candidate = {
                    "mode": mode,
                    "selected_training_mode": _mode_label(mode),
                    "ridge_alpha": ridge_alpha,
                    "train_history_hours": history_hours,
                    "train_history_label": _history_label(history_hours),
                    "holdout_metrics": validation_metrics,
                    "fit_row_count": fit_count,
                }
                candidates.append(candidate)
                if (
                    best_candidate is None
                    or validation_metrics["mae"] < best_candidate["holdout_metrics"]["mae"]
                ):
                    best_candidate = candidate

    if best_candidate is None:
        raise ValueError("No valid model-selection candidates were produced.")

    top_candidates = sorted(
        candidates,
        key=lambda item: (
            item["holdout_metrics"]["mae"],
            item["holdout_metrics"]["rmse"],
        ),
    )[:5]
    return {
        **best_candidate,
        "candidate_count": len(candidates),
        "top_candidates": [dict(item) for item in top_candidates],
    }


def train_target(rows, target_field: str) -> dict[str, object]:
    split = build_supervised_dataset(rows, target_field=target_field)
    selected_candidate = _select_candidate(split)
    train_rows = len(split.train_target)
    train_start = (
        0
        if selected_candidate["train_history_hours"] is None
        else max(0, train_rows - selected_candidate["train_history_hours"])
    )

    direct_model = train_ridge_regression(
        features=split.train_features[train_start:train_rows],
        target=split.train_target[train_start:train_rows],
        feature_names=split.feature_names,
        ridge_alpha=selected_candidate["ridge_alpha"],
    )
    direct_predictions = [direct_model.predict_one(row) for row in split.test_features]
    direct_metrics = evaluate_predictions(split.test_target, direct_predictions)

    residual_target = [
        actual - naive
        for actual, naive in zip(
            split.train_target[train_start:train_rows],
            split.train_naive_previous_hour[train_start:train_rows],
        )
    ]
    residual_model = train_ridge_regression(
        features=split.train_features[train_start:train_rows],
        target=residual_target,
        feature_names=split.feature_names,
        ridge_alpha=selected_candidate["ridge_alpha"],
    )
    residual_predictions = [residual_model.predict_one(row) for row in split.test_features]
    blended_predictions = [
        naive + delta for naive, delta in zip(split.naive_previous_hour, residual_predictions)
    ]
    blended_metrics = evaluate_predictions(split.test_target, blended_predictions)

    selected_mode = selected_candidate["selected_training_mode"]
    if selected_mode == "residual_over_previous_hour":
        model = residual_model
        predictions = blended_predictions
        ridge_metrics = blended_metrics
    else:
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
        "selected_ridge_alpha": selected_candidate["ridge_alpha"],
        "selected_train_history_hours": selected_candidate["train_history_hours"],
        "benchmark_candidate_count": selected_candidate["candidate_count"],
        "benchmark_holdout_metrics": selected_candidate["holdout_metrics"],
        "benchmark_top_candidates": selected_candidate["top_candidates"],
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
