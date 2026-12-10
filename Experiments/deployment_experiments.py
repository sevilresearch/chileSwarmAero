import contextlib
import csv
import io
import math
import random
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


ROWS = 15
COLUMNS = 30
DRONE_COUNT = 3
TRIALS = 20
TASK_MODE = "mixed"
DEPLOYMENT_STRATEGIES = ("centralized", "distributed", "random")
PLANNERS = (LPPlanner, PCPPlanner)
METRICS = (
    "coverage",
    "simulated_time",
    "path_length",
    "energy",
    "collisions",
    "revisit_count",
    "idle_time",
    "efficiency",
)


def deployment_positions(strategy, rows, columns, drone_count, seed):
    """Return reproducible grid start positions for one deployment type."""
    if strategy == "centralized":
        # Adjacent launch pads at the near edge of the field.
        return [(index, 0) for index in range(drone_count)]

    if strategy == "distributed":
        if drone_count == 1:
            return [(rows // 2, 0)]
        return [
            (round(index * (rows - 1) / (drone_count - 1)), 0)
            for index in range(drone_count)
        ]

    if strategy == "random":
        candidates = [
            (row, col)
            for row in range(rows)
            for col in range(columns)
        ]
        return random.Random(seed).sample(candidates, drone_count)

    raise ValueError(f"Unknown deployment strategy: {strategy}")


def create_drones(strategy, seed):
    positions = deployment_positions(
        strategy,
        ROWS,
        COLUMNS,
        DRONE_COUNT,
        seed,
    )
    return [
        Drone(drone_id=index, x=row, y=col)
        for index, (row, col) in enumerate(positions)
    ]


def run_suite(trials=TRIALS):
    records = []
    total_runs = trials * len(DEPLOYMENT_STRATEGIES) * len(PLANNERS)
    run_number = 0

    for trial in range(1, trials + 1):
        field_seed = 20260907 + trial
        deployment_seed = field_seed + 2_000_003

        for strategy in DEPLOYMENT_STRATEGIES:
            for planner_class in PLANNERS:
                run_number += 1
                grid = Grid(
                    ROWS,
                    COLUMNS,
                    task_mode=TASK_MODE,
                    obstacle_rate=0.0,
                    seed=field_seed,
                )
                drones = create_drones(strategy, deployment_seed)
                planner = planner_class(grid, drones, sweep_axis="row")

                with contextlib.redirect_stdout(io.StringIO()):
                    result = run_simulation(grid, drones, planner)

                record = {
                    "trial": trial,
                    "field_seed": field_seed,
                    "deployment_seed": deployment_seed,
                    "planner": planner_class.__name__,
                    "deployment_strategy": strategy,
                    "start_positions": "|".join(
                        f"{drone.start_position[0]}:{drone.start_position[1]}"
                        for drone in drones
                    ),
                    "rows": ROWS,
                    "columns": COLUMNS,
                    "drone_count": DRONE_COUNT,
                    "task_mode": TASK_MODE,
                    "completed": result["coverage"] >= 99.999,
                    **result,
                }
                records.append(record)

                if run_number % 20 == 0 or run_number == total_runs:
                    print(f"Completed {run_number}/{total_runs} runs.")

    return records


def summarize(records):
    groups = {}
    for record in records:
        key = (record["planner"], record["deployment_strategy"])
        groups.setdefault(key, []).append(record)

    summaries = []
    for (planner, strategy), group in sorted(groups.items()):
        row = {
            "planner": planner,
            "deployment_strategy": strategy,
            "trials": len(group),
            "completion_rate": mean(
                1.0 if record["completed"] else 0.0
                for record in group
            ),
        }

        for metric in METRICS:
            values = [float(record[metric]) for record in group]
            average = mean(values)
            standard_deviation = stdev(values) if len(values) > 1 else 0.0
            margin = 1.96 * standard_deviation / math.sqrt(len(values))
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
    raw_path = PROJECT_ROOT / "logs" / "deployment_experiment_results.csv"
    summary_path = PROJECT_ROOT / "logs" / "deployment_experiment_summary.csv"

    records = run_suite()
    summaries = summarize(records)
    write_csv(records, raw_path)
    write_csv(summaries, summary_path)

    print("\nDeployment experiment completed.")
    print(f"- Field: {ROWS}x{COLUMNS}")
    print(f"- Trials per condition: {TRIALS}")
    print(f"- Total runs: {len(records)}")
    print("- Planners: LPPlanner and PCPPlanner")
    print("- Strategies: centralized, distributed, and random")


if __name__ == "__main__":
    main()
