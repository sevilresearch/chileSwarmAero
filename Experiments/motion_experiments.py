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


ROWS = 15
COLUMNS = 30
DRONE_COUNT = 3
TRIALS = 20
TASK_MODES = ("mixed", "clustered")
SPEEDS = (1.0, 2.0, 3.0)
TASK_DELAYS = (0.0, 0.5, 1.5)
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


def create_drones():
    return [
        Drone(drone_id=index, x=index, y=0)
        for index in range(DRONE_COUNT)
    ]


def run_suite(trials=TRIALS):
    records = []
    total_runs = (
        trials
        * len(TASK_MODES)
        * len(SPEEDS)
        * len(TASK_DELAYS)
        * len(PLANNERS)
    )
    run_number = 0

    for trial in range(1, trials + 1):
        field_seed = 20260907 + trial
        for task_mode in TASK_MODES:
            for speed in SPEEDS:
                for task_delay in TASK_DELAYS:
                    for planner_class in PLANNERS:
                        run_number += 1
                        grid = Grid(
                            ROWS,
                            COLUMNS,
                            task_mode=task_mode,
                            obstacle_rate=0.0,
                            seed=field_seed,
                        )
                        drones = create_drones()
                        planner = planner_class(
                            grid,
                            drones,
                            sweep_axis="row",
                        )

                        with contextlib.redirect_stdout(io.StringIO()):
                            result = run_simulation(
                                grid,
                                drones,
                                planner,
                                movement_speed_cells_per_second=speed,
                                simulated_task_delay=task_delay,
                            )

                        records.append({
                            "trial": trial,
                            "field_seed": field_seed,
                            "planner": planner_class.__name__,
                            "task_mode": task_mode,
                            "speed_cells_per_second": speed,
                            "task_delay_seconds": task_delay,
                            "rows": ROWS,
                            "columns": COLUMNS,
                            "drone_count": DRONE_COUNT,
                            "completed": result["coverage"] >= 99.999,
                            **result,
                        })

                        if run_number % 100 == 0 or run_number == total_runs:
                            print(f"Completed {run_number}/{total_runs} runs.")

    return records


def summarize(records):
    groups = {}
    for record in records:
        key = (
            record["planner"],
            record["task_mode"],
            record["speed_cells_per_second"],
            record["task_delay_seconds"],
        )
        groups.setdefault(key, []).append(record)

    summaries = []
    for key, group in sorted(groups.items()):
        planner, task_mode, speed, task_delay = key
        row = {
            "planner": planner,
            "task_mode": task_mode,
            "speed_cells_per_second": speed,
            "task_delay_seconds": task_delay,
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
    raw_path = PROJECT_ROOT / "logs" / "motion_experiment_results.csv"
    summary_path = PROJECT_ROOT / "logs" / "motion_experiment_summary.csv"

    records = run_suite()
    summaries = summarize(records)
    write_csv(records, raw_path)
    write_csv(summaries, summary_path)

    print("\nMotion-realism experiment completed.")
    print(f"- Field: {ROWS}x{COLUMNS}")
    print(f"- Trials per condition: {TRIALS}")
    print(f"- Total runs: {len(records)}")
    print("- Planners: LPPlanner and PCPPlanner")
    print(f"- Task modes: {TASK_MODES}")
    print(f"- Speeds: {SPEEDS} cells/s")
    print(f"- Task delays: {TASK_DELAYS} s")


if __name__ == "__main__":
    main()
