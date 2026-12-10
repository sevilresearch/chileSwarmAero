"""Evaluate camera predictions against the Unreal farm build manifest."""

import argparse
import csv
from pathlib import Path
from statistics import fmean


LABELS = ("inspection", "watering", "planting")
TASK_PROFILES = {
    "inspection": {
        "color": "red",
        "state": "mature",
        "density": "dense",
    },
    "watering": {
        "color": "yellow",
        "state": "stressed",
        "density": "moderate",
    },
    "planting": {
        "color": "green",
        "state": "seedling",
        "density": "sparse",
    },
}


def _read_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    if not rows:
        raise ValueError(f"CSV contains no data rows: {path}")
    return rows


def _index_rows(rows, path):
    indexed = {}
    for record in rows:
        try:
            key = (int(record["row"]), int(record["column"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Every record in {path} must contain integer row and "
                "column fields."
            ) from error
        if key in indexed:
            raise ValueError(f"Duplicate crop station {key} in {path}.")
        indexed[key] = record
    return indexed


def _write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def evaluate_perception(
        ground_truth_path,
        predictions_path,
        output_directory=None,
        grid_shape=None,
):
    """Join truth and predictions by station and export evaluation tables."""
    ground_truth_path = Path(ground_truth_path).resolve()
    predictions_path = Path(predictions_path).resolve()
    if output_directory is None:
        output_directory = predictions_path.parent / "perception_evaluation"
    output_directory = Path(output_directory).resolve()

    truth_rows = _read_csv(ground_truth_path)
    prediction_rows = _read_csv(predictions_path)
    if grid_shape is not None:
        rows, columns = grid_shape
        if rows < 1 or columns < 1:
            raise ValueError("grid_shape dimensions must be positive.")
        truth_rows = [
            record for record in truth_rows
            if int(record["row"]) < rows
            and int(record["column"]) < columns
        ]
    truth = _index_rows(truth_rows, ground_truth_path)
    predictions = _index_rows(prediction_rows, predictions_path)

    if set(truth) != set(predictions):
        missing_predictions = sorted(set(truth) - set(predictions))
        unexpected_predictions = sorted(set(predictions) - set(truth))
        raise ValueError(
            "Ground-truth and prediction stations differ. "
            f"Missing predictions: {missing_predictions[:10]}; "
            f"unexpected predictions: {unexpected_predictions[:10]}."
        )

    confusion = {
        actual: {predicted: 0 for predicted in LABELS}
        for actual in LABELS
    }
    cell_results = []
    confidence_values = []

    for row, column in sorted(truth):
        truth_record = truth[(row, column)]
        prediction = predictions[(row, column)]
        actual_task = truth_record.get("task_type", "")
        predicted_task = prediction.get("recommended_task", "")
        if actual_task not in LABELS:
            raise ValueError(
                f"Unknown ground-truth task {actual_task!r} at "
                f"({row}, {column})."
            )
        if predicted_task not in LABELS:
            raise ValueError(
                f"Unknown predicted task {predicted_task!r} at "
                f"({row}, {column})."
            )

        confusion[actual_task][predicted_task] += 1
        expected = TASK_PROFILES[actual_task]
        confidence = float(
            prediction.get("visual_confidence_percent", 0.0)
        )
        confidence_values.append(confidence)
        cell_results.append({
            "row": row,
            "row_label": row + 1,
            "column": column,
            "station_label": column + 1,
            "image_path": prediction.get("image_path", ""),
            "ground_truth_task": actual_task,
            "predicted_task": predicted_task,
            "task_correct": actual_task == predicted_task,
            "ground_truth_color": expected["color"],
            "predicted_color": prediction.get(
                "detected_crop_color", "unknown"
            ),
            "color_correct": (
                expected["color"]
                == prediction.get("detected_crop_color", "unknown")
            ),
            "ground_truth_state": expected["state"],
            "predicted_state": prediction.get(
                "detected_crop_state", "unknown"
            ),
            "ground_truth_density": expected["density"],
            "predicted_density": prediction.get(
                "relative_density_class", "unknown"
            ),
            "visual_confidence_percent": confidence,
            "crop_texture_percent": prediction.get(
                "crop_texture_percent", ""
            ),
        })

    total = len(cell_results)
    correct = sum(record["task_correct"] for record in cell_results)
    color_correct = sum(record["color_correct"] for record in cell_results)
    class_metrics = []
    for label in LABELS:
        true_positive = confusion[label][label]
        false_positive = sum(
            confusion[actual][label]
            for actual in LABELS
            if actual != label
        )
        false_negative = sum(
            confusion[label][predicted]
            for predicted in LABELS
            if predicted != label
        )
        truth_count = sum(confusion[label].values())
        prediction_count = sum(
            confusion[actual][label] for actual in LABELS
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0.0
        )
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        class_metrics.append({
            "class": label,
            "ground_truth_count": truth_count,
            "prediction_count": prediction_count,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        })

    macro_precision = fmean(
        record["precision"] for record in class_metrics
    )
    macro_recall = fmean(record["recall"] for record in class_metrics)
    macro_f1 = fmean(record["f1_score"] for record in class_metrics)
    summary = {
        "ground_truth_source": str(ground_truth_path),
        "prediction_source": str(predictions_path),
        "evaluated_cells": total,
        "correct_task_predictions": correct,
        "task_accuracy": correct / total,
        "task_accuracy_percent": 100.0 * correct / total,
        "correct_color_predictions": color_correct,
        "color_accuracy_percent": 100.0 * color_correct / total,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1_score": macro_f1,
        "minimum_confidence_percent": min(confidence_values),
        "mean_confidence_percent": fmean(confidence_values),
        "maximum_confidence_percent": max(confidence_values),
        "misclassified_cells": total - correct,
    }

    output_directory.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_directory / "ground_truth_snapshot.csv",
        (
            "row", "row_label", "column", "station_label",
            "world_x_m", "world_y_m", "task_type", "crop_state",
        ),
        [
            {
                field: record.get(field, "")
                for field in (
                    "row", "row_label", "column", "station_label",
                    "world_x_m", "world_y_m", "task_type", "crop_state",
                )
            }
            for record in truth_rows
        ],
    )
    _write_csv(
        output_directory / "perception_cell_results.csv",
        cell_results[0].keys(),
        cell_results,
    )
    _write_csv(
        output_directory / "perception_class_metrics.csv",
        class_metrics[0].keys(),
        class_metrics,
    )
    _write_csv(
        output_directory / "perception_confusion_matrix.csv",
        ("ground_truth", *LABELS),
        [
            {"ground_truth": actual, **confusion[actual]}
            for actual in LABELS
        ],
    )
    _write_csv(
        output_directory / "perception_summary.csv",
        ("metric", "value"),
        [
            {"metric": metric, "value": value}
            for metric, value in summary.items()
        ],
    )

    return {
        "summary": summary,
        "class_metrics": class_metrics,
        "confusion_matrix": confusion,
        "output_directory": output_directory,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one mission's crop predictions against the saved "
            "Unreal farm construction manifest."
        )
    )
    parser.add_argument("ground_truth_csv", type=Path)
    parser.add_argument("predictions_csv", type=Path)
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()

    result = evaluate_perception(
        args.ground_truth_csv,
        args.predictions_csv,
        args.output_directory,
    )
    summary = result["summary"]
    print(f"Evaluated cells: {summary['evaluated_cells']}")
    print(
        "Task accuracy: "
        f"{summary['task_accuracy_percent']:.2f}% "
        f"({summary['correct_task_predictions']}/"
        f"{summary['evaluated_cells']})"
    )
    print(f"Macro F1: {summary['macro_f1_score']:.4f}")
    print(
        "Confidence min/mean/max: "
        f"{summary['minimum_confidence_percent']:.2f}% / "
        f"{summary['mean_confidence_percent']:.2f}% / "
        f"{summary['maximum_confidence_percent']:.2f}%"
    )
    print(f"Saved evaluation tables to: {result['output_directory']}")


if __name__ == "__main__":
    main()
