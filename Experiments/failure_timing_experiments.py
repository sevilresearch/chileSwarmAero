"""Failure-timing sensitivity experiment for Progress Report 6.

Each LP/PCP pair uses the same field seed, task mode, obstacle rate, failed
vehicle, and failure threshold. Failures are injected after 10%, 50%, or 80%
of the coverable cells have been completed so that timing and failed-UAV
identity can be evaluated independently of random field differences.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from statistics import mean, stdev


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Environment.drone import Drone
from Environment.grid import Grid
from Experiments.run_experiments import run_simulation
from Planners.lp_planner import LPPlanner
from Planners.pcp_planner import PCPPlanner


ROWS = 7
COLUMNS = 15
DRONE_COUNT = 3
TRIALS = 20
TASK_MODES = (
    "uniform",
    "all_watering",
    "all_planting",
    "mixed",
    "clustered",
)
OBSTACLE_RATES = (0.0, 0.05)
FAILURE_TIMINGS = {
    "early": 0.10,
    "middle": 0.50,
    "late": 0.80,
}
FAILED_DRONE_IDS = tuple(range(DRONE_COUNT))
PLANNERS = (LPPlanner, PCPPlanner)
SUMMARY_METRICS = (
    "coverage",
    "simulated_time",
    "path_length",
    "actual_failure_progress_percent",
    "recovery_simulated_time",
)


def failure_threshold(coverable_cells: int, fraction: float) -> int:
    """Return a valid completed-cell threshold for an in-mission failure."""
    if coverable_cells < 2:
        raise ValueError("At least two coverable cells are required.")
    if not 0 < fraction < 1:
        raise ValueError("Failure timing fraction must be between 0 and 1.")
    return min(coverable_cells - 1, max(1, math.ceil(
        coverable_cells * fraction
    )))


def create_drones(drone_count: int = DRONE_COUNT) -> list[Drone]:
    """Create the same near-edge launch arrangement as the core study."""
    return [Drone(drone_id, 0, drone_id) for drone_id in range(drone_count)]


def _coverable_cells(grid: Grid) -> int:
    return sum(cell != -1 for row in grid.cells for cell in row)


def run_suite(
        trials: int = TRIALS,
        task_modes: Sequence[str] = TASK_MODES,
        obstacle_rates: Sequence[float] = OBSTACLE_RATES,
        failure_timings: Mapping[str, float] = FAILURE_TIMINGS,
        failed_drone_ids: Iterable[int] = FAILED_DRONE_IDS,
        planners: Sequence[type] = PLANNERS,
) -> list[dict]:
    """Run matched LP/PCP trials across failure time and UAV identity."""
    if trials < 1:
        raise ValueError("trials must be positive.")

    failed_drone_ids = tuple(failed_drone_ids)
    total_runs = (
        trials
        * len(task_modes)
        * len(obstacle_rates)
        * len(failure_timings)
        * len(failed_drone_ids)
        * len(planners)
    )
    records = []
    run_number = 0

    for trial in range(1, trials + 1):
        seed = 20260906 + trial
        for task_mode in task_modes:
            for obstacle_rate in obstacle_rates:
                for timing_name, timing_fraction in failure_timings.items():
                    for failed_drone_id in failed_drone_ids:
                        for planner_class in planners:
                            run_number += 1
                            grid = Grid(
                                ROWS,
                                COLUMNS,
                                task_mode=task_mode,
                                obstacle_rate=obstacle_rate,
                                seed=seed,
                            )
                            coverable_cells = _coverable_cells(grid)
                            threshold = failure_threshold(
                                coverable_cells,
                                timing_fraction,
                            )
                            drones = create_drones()
                            planner = planner_class(
                                grid,
                                drones,
                                sweep_axis="column",
                            )

                            with contextlib.redirect_stdout(io.StringIO()):
                                result = run_simulation(
                                    grid,
                                    drones,
                                    planner,
                                    failure_drone_id=failed_drone_id,
                                    failure_after_completed_cells=threshold,
                                )

                            completed_at_failure = result[
                                "completed_cells_at_failure"
                            ]
                            if not result["failure_injected"]:
                                raise RuntimeError(
                                    "Configured failure was not injected for "
                                    f"{planner_class.__name__}, {timing_name}, "
                                    f"Drone{failed_drone_id + 1}."
                                )

                            record = {
                                "trial": trial,
                                "seed": seed,
                                "planner": planner_class.__name__,
                                "failure_timing": timing_name,
                                "failure_fraction": timing_fraction,
                                "configured_failed_drone": failed_drone_id + 1,
                                "failure_threshold_cells": threshold,
                                "completed_cells_at_failure": (
                                    completed_at_failure
                                ),
                                "actual_failure_progress_percent": (
                                    100.0
                                    * completed_at_failure
                                    / coverable_cells
                                ),
                                "remaining_cells_at_failure": (
                                    coverable_cells - completed_at_failure
                                ),
                                "task_mode": task_mode,
                                "obstacle_rate": obstacle_rate,
                                "rows": ROWS,
                                "columns": COLUMNS,
                                "drone_count": DRONE_COUNT,
                                "coverable_cells": coverable_cells,
                                "completed": result["coverage"] >= 99.999,
                                "recovery_detected": (
                                    result["recovery_simulated_time"]
                                    is not None
                                ),
                                **result,
                            }
                            records.append(record)

                            if run_number % 200 == 0 or run_number == total_runs:
                                print(
                                    f"Completed {run_number}/{total_runs} runs."
                                )

    return records


def _metric_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "sd": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    average = mean(values)
    standard_deviation = stdev(values) if len(values) > 1 else 0.0
    margin = 1.96 * standard_deviation / math.sqrt(len(values))
    return {
        "count": len(values),
        "mean": average,
        "sd": standard_deviation,
        "ci95_low": average - margin,
        "ci95_high": average + margin,
    }


def summarize(records: Sequence[dict]) -> list[dict]:
    """Aggregate each planner/timing/failed-UAV condition."""
    groups: dict[tuple, list[dict]] = {}
    group_fields = (
        "planner",
        "failure_timing",
        "failure_fraction",
        "configured_failed_drone",
    )
    for record in records:
        key = tuple(record[field] for field in group_fields)
        groups.setdefault(key, []).append(record)

    summaries = []
    for key, group in sorted(groups.items()):
        row = dict(zip(group_fields, key))
        row["runs"] = len(group)
        row["completion_rate"] = mean(
            1.0 if record["completed"] else 0.0
            for record in group
        )
        row["direct_lane_takeover_rate"] = mean(
            1.0 if record["recovery_detected"] else 0.0
            for record in group
        )

        for metric in SUMMARY_METRICS:
            values = [
                float(record[metric])
                for record in group
                if record[metric] is not None
            ]
            metric_result = _metric_summary(values)
            for name, value in metric_result.items():
                row[f"{metric}_{name}"] = value

        summaries.append(row)
    return summaries


def write_csv(records: Sequence[dict], path: Path) -> None:
    if not records:
        raise ValueError("Cannot write an empty experiment result.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(records)} rows to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run early/middle/late UAV failure sensitivity trials."
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=TRIALS,
        help="Trials per task-mode and obstacle-rate condition.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "logs",
        help="Directory for raw and summary CSV files.",
    )
    args = parser.parse_args()

    records = run_suite(trials=args.trials)
    summaries = summarize(records)
    raw_path = args.output_dir / "failure_timing_results.csv"
    summary_path = args.output_dir / "failure_timing_summary.csv"
    write_csv(records, raw_path)
    write_csv(summaries, summary_path)

    print("\nFailure-timing experiment design:")
    print(f"- Grid: {ROWS}x{COLUMNS}")
    print(f"- Trials per field condition: {args.trials}")
    print(f"- Total runs: {len(records)}")
    print("- Planners: LPPlanner and PCPPlanner")
    print("- Failure timing: 10%, 50%, and 80% of coverable cells")
    print("- Failed UAV identities: Drone1, Drone2, and Drone3")
    print("- Matched factors: seed, task mode, and obstacle rate")


if __name__ == "__main__":
    main()
