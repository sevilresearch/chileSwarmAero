import csv
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_PATH = (
    PROJECT_ROOT / "logs" / "airsim_validation_results_v2.csv"
)

METADATA_FIELDS = (
    "recorded_at_utc",
    "mission_id",
    "scenario",
    "validation_passed",
    "rows",
    "columns",
    "drone_count",
    "task_mode",
    "seed",
    "velocity_mps",
    "altitude_ned_m",
    "row_spacing_m",
    "column_spacing_m",
    "scan_start_y_m",
    "failure_after_completed_cells",
)

RESULT_FIELDS = (
    "planner",
    "mode",
    "completion_time",
    "simulated_time",
    "operation_time",
    "coverage",
    "path_length",
    "physical_distance_m",
    "energy",
    "collisions",
    "airsim_collisions",
    "images_captured",
    "camera_controlled_actions",
    "camera_action_mismatches",
    "mean_crop_texture_percent",
    "perceived_sparse_cells",
    "perceived_moderate_cells",
    "perceived_dense_cells",
    "revisit_count",
    "idle_time",
    "efficiency",
    "inspection_tasks",
    "watering_tasks",
    "planting_tasks",
    "landing_completed",
    "failure_injected",
    "failed_drone",
    "failure_cell",
    "failure_lane",
    "recovery_time",
    "recovery_simulated_time",
    "recovery_helper_drone",
    "recovery_cell",
)

FIELDNAMES = METADATA_FIELDS + RESULT_FIELDS


def append_airsim_validation_result(
        result,
        *,
        mission_id,
        scenario,
        validation_passed,
        rows,
        columns,
        drone_count,
        task_mode,
        seed,
        controller,
        failure_after_completed_cells=None,
        results_path=DEFAULT_RESULTS_PATH,
):
    """Append one reproducible AirSim mission result to the master ledger."""
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "mission_id": mission_id,
        "scenario": scenario,
        "validation_passed": validation_passed,
        "rows": rows,
        "columns": columns,
        "drone_count": drone_count,
        "task_mode": task_mode,
        "seed": "" if seed is None else seed,
        "velocity_mps": controller.velocity,
        "altitude_ned_m": controller.altitude,
        "row_spacing_m": controller.row_spacing,
        "column_spacing_m": controller.column_spacing,
        "scan_start_y_m": controller.scan_start_y,
        "failure_after_completed_cells": (
            "" if failure_after_completed_cells is None
            else failure_after_completed_cells
        ),
    }
    record.update({field: result.get(field) for field in RESULT_FIELDS})

    write_header = not results_path.exists() or results_path.stat().st_size == 0
    with results_path.open("a", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(record)

    print(f"Saved AirSim validation result to: {results_path}")
    return results_path
