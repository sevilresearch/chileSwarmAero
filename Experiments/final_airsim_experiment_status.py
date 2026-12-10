"""Track the remaining final-configuration AirSim experiment runs."""

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Experiments.airsim_results import DEFAULT_RESULTS_PATH


DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "logs" / "final_airsim_experiment_status.csv"
)

FINAL_CONFIGURATION = {
    "velocity_mps": 2.0,
    "altitude_ned_m": -3.0,
    "row_spacing_m": 2.0,
    "column_spacing_m": 5.0,
    "scan_start_y_m": 1.5,
}

EXPERIMENT_TARGETS = (
    {
        "experiment": "LP unequal-workload full field",
        "planner": "WorkloadBalancingLPPlanner",
        "scenario": "unequal_workload_full_field",
        "rows": 15,
        "columns": 12,
        "failure_after_completed_cells": "",
        # AirSim is the integration/visual validation. Statistical evidence
        # comes from the randomized multi-seed offline experiment suite, so
        # one successful final-configuration AirSim mission is sufficient.
        "target_runs": 1,
    },
    {
        "experiment": "PCP unequal-workload full field",
        "planner": "PCPPlanner",
        "scenario": "unequal_workload_full_field",
        "rows": 15,
        "columns": 12,
        "failure_after_completed_cells": "",
        "target_runs": 1,
    },
    {
        "experiment": "LP early failure",
        "planner": "LPPlanner",
        "scenario": "early_single_uav_failure",
        "rows": 6,
        "columns": 12,
        "failure_after_completed_cells": "8",
        "target_runs": 1,
    },
    {
        "experiment": "LP middle failure",
        "planner": "LPPlanner",
        "scenario": "middle_single_uav_failure",
        "rows": 6,
        "columns": 12,
        "failure_after_completed_cells": "36",
        "target_runs": 1,
    },
    {
        "experiment": "LP late failure",
        "planner": "LPPlanner",
        "scenario": "late_single_uav_failure",
        "rows": 6,
        "columns": 12,
        "failure_after_completed_cells": "58",
        "target_runs": 1,
    },
)


def _read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as input_file:
        return list(csv.DictReader(input_file))


def _is_true(value):
    return str(value).strip().lower() in {"1", "true", "yes"}


def _float_matches(record, field, expected, tolerance=1e-9):
    try:
        return abs(float(record[field]) - expected) <= tolerance
    except (KeyError, TypeError, ValueError):
        return False


def record_matches_target(record, target):
    """Return whether one ledger record satisfies a final-run target."""
    if not _is_true(record.get("validation_passed")):
        return False
    if record.get("planner") != target["planner"]:
        return False
    if record.get("scenario") != target["scenario"]:
        return False
    if str(record.get("rows", "")) != str(target["rows"]):
        return False
    if str(record.get("columns", "")) != str(target["columns"]):
        return False
    if str(record.get("failure_after_completed_cells", "")) != str(
        target["failure_after_completed_cells"]
    ):
        return False
    return all(
        _float_matches(record, field, expected)
        for field, expected in FINAL_CONFIGURATION.items()
    )


def perception_accuracy_for_mission(mission_id, project_root=PROJECT_ROOT):
    """Read the independent task accuracy produced after one mission."""
    summary_path = (
        Path(project_root)
        / "logs" / "crop_scans" / mission_id
        / "perception_evaluation" / "perception_summary.csv"
    )
    rows = _read_csv(summary_path)
    metrics = {row["metric"]: row["value"] for row in rows}
    try:
        return float(metrics["task_accuracy_percent"])
    except (KeyError, TypeError, ValueError):
        return None


def build_status_rows(records, project_root=PROJECT_ROOT):
    """Build the final experiment checklist from the AirSim ledger."""
    status_rows = []
    for target in EXPERIMENT_TARGETS:
        matching = [
            record for record in records
            if record_matches_target(record, target)
        ]
        validated = []
        for record in matching:
            mission_id = record.get("mission_id", "")
            accuracy = perception_accuracy_for_mission(
                mission_id,
                project_root,
            )
            if accuracy is not None and accuracy >= 99.999:
                validated.append(record)

        target_runs = target["target_runs"]
        completed_runs = len(validated)
        remaining_runs = max(0, target_runs - completed_runs)
        status_rows.append({
            **target,
            "eligible_ledger_runs": len(matching),
            "perception_validated_runs": completed_runs,
            "remaining_runs": remaining_runs,
            "status": "COMPLETE" if remaining_runs == 0 else "PENDING",
            "mission_ids": ";".join(
                record.get("mission_id", "") for record in validated
            ),
        })
    return status_rows


def write_status(
        results_path=DEFAULT_RESULTS_PATH,
        output_path=DEFAULT_OUTPUT_PATH,
):
    records = _read_csv(results_path)
    status_rows = build_status_rows(records)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=status_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(status_rows)

    print("\n===== FINAL AIRSIM EXPERIMENT STATUS =====")
    for row in status_rows:
        print(
            f"{row['status']:8} | {row['experiment']}: "
            f"{row['perception_validated_runs']}/{row['target_runs']} "
            "validated runs"
        )
    print(
        "Remaining AirSim runs: "
        f"{sum(row['remaining_runs'] for row in status_rows)}"
    )
    print(f"Saved status table to: {output_path}")
    return status_rows


if __name__ == "__main__":
    write_status()
