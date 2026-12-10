import contextlib
import csv
import io
import math
import sys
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
FAILURE_SCENARIOS = {
    "normal": (),
    "one_frozen": (2,),
    "two_frozen": (1, 2),
}
PLANNERS = (LPPlanner, PCPPlanner)
METRICS = (
    "coverage",
    "simulated_time",
    "path_length",
    "energy",
    "collisions",
    "revisit_count",
    "idle_time",
)


def create_drones(frozen_ids):
    drones = [Drone(drone_id, 0, drone_id) for drone_id in range(DRONE_COUNT)]
    for drone_id in frozen_ids:
        drones[drone_id].freeze()
    return drones


def run_suite(trials=TRIALS):
    records = []
    total_runs = (
        trials
        * len(TASK_MODES)
        * len(OBSTACLE_RATES)
        * len(FAILURE_SCENARIOS)
        * len(PLANNERS)
    )
    run_number = 0

    for trial in range(1, trials + 1):
        seed = 20260906 + trial
        for task_mode in TASK_MODES:
            for obstacle_rate in OBSTACLE_RATES:
                for failure_name, frozen_ids in FAILURE_SCENARIOS.items():
                    for planner_class in PLANNERS:
                        run_number += 1
                        grid = Grid(
                            ROWS,
                            COLUMNS,
                            task_mode=task_mode,
                            obstacle_rate=obstacle_rate,
                            seed=seed,
                        )
                        drones = create_drones(frozen_ids)
                        planner = planner_class(grid, drones)

                        # Keep batch output compact while retaining mission results.
                        with contextlib.redirect_stdout(io.StringIO()):
                            result = run_simulation(grid, drones, planner)

                        record = {
                            "trial": trial,
                            "seed": seed,
                            "planner": planner_class.__name__,
                            "failure_scenario": failure_name,
                            "frozen_drones": ",".join(
                                str(drone_id + 1) for drone_id in frozen_ids
                            ),
                            "task_mode": task_mode,
                            "obstacle_rate": obstacle_rate,
                            "rows": ROWS,
                            "columns": COLUMNS,
                            "drone_count": DRONE_COUNT,
                            "coverable_cells": sum(
                                cell != -1
                                for row in grid.cells
                                for cell in row
                            ),
                            "completed": result["coverage"] >= 99.999,
                            **result,
                        }
                        records.append(record)

                        if run_number % 100 == 0 or run_number == total_runs:
                            print(f"Completed {run_number}/{total_runs} runs.")

    return records


def summarize(records):
    groups = {}
    group_fields = (
        "planner",
        "failure_scenario",
        "task_mode",
        "obstacle_rate",
    )

    for record in records:
        key = tuple(record[field] for field in group_fields)
        groups.setdefault(key, []).append(record)

    summaries = []
    for key, group in sorted(groups.items()):
        row = dict(zip(group_fields, key))
        row["trials"] = len(group)
        row["completion_rate"] = mean(
            1.0 if record["completed"] else 0.0 for record in group
        )

        for metric in METRICS:
            values = [float(record[metric]) for record in group]
            average = mean(values)
            standard_deviation = stdev(values) if len(values) > 1 else 0.0
            margin = (
                1.96 * standard_deviation / math.sqrt(len(values))
                if values else 0.0
            )
            row[f"{metric}_mean"] = average
            row[f"{metric}_sd"] = standard_deviation
            row[f"{metric}_ci95_low"] = average - margin
            row[f"{metric}_ci95_high"] = average + margin

        summaries.append(row)

    return summaries


def write_csv(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(records)} rows to {path}")


def main():
    raw_path = PROJECT_ROOT / "logs" / "paper_experiment_results.csv"
    summary_path = PROJECT_ROOT / "logs" / "paper_experiment_summary.csv"

    records = run_suite()
    summaries = summarize(records)
    write_csv(records, raw_path)
    write_csv(summaries, summary_path)

    print("\nExperiment design:")
    print(f"- Grid: {ROWS}x{COLUMNS}")
    print(f"- Trials per condition: {TRIALS}")
    print(f"- Total runs: {len(records)}")
    print("- Planners: LPPlanner and PCPPlanner")
    print("- Failures: normal, one frozen UAV, two frozen UAVs")
    print(
        "- Task modes: inspection, watering, planting, mixed, and clustered"
    )
    print("- Obstacle rates: 0% and 5%")


if __name__ == "__main__":
    main()
