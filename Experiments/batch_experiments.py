from Environment.grid import Grid
from Environment.drone import Drone
from Planners.pcp_planner import PCPPlanner
from Planners.lp_planner import LPPlanner
from Planners.baseline_planner import BaselinePlanner
from Experiments.run_experiments import run_simulation, save_results


def create_drones(num_drones):
    return [Drone(i, 0, i) for i in range(num_drones)]


def run_batch_experiments():
    planner_classes = [
        PCPPlanner,
        LPPlanner,
        BaselinePlanner
    ]

    obstacle_rates = [0.0, 0.05, 0.15, 0.25]
    drone_counts = [1, 2, 3, 4, 5]
    grid_sizes = [
        (7, 15),
        (10, 20),
        (15, 30)
    ]

    all_results = []

    for rows, cols in grid_sizes:
        for num_drones in drone_counts:
            for obstacle_rate in obstacle_rates:
                for planner_class in planner_classes:

                    grid = Grid(
                        rows,
                        cols,
                        task_mode="mixed",
                        obstacle_rate=obstacle_rate
                    )

                    drones = create_drones(num_drones)
                    planner = planner_class(grid, drones)

                    result = run_simulation(grid, drones, planner)

                    result["rows"] = rows
                    result["cols"] = cols
                    result["num_drones"] = num_drones
                    result["obstacle_rate"] = obstacle_rate

                    all_results.append(result)

                    print(
                        f"Done: {planner_class.__name__}, "
                        f"{rows}x{cols}, "
                        f"{num_drones} drones, "
                        f"obstacles={obstacle_rate}"
                    )

    save_results(all_results, filename="logs/batch_results.csv")

    print("\nBatch experiments completed.")
    print("Saved to logs/batch_results.csv")


if __name__ == "__main__":
    run_batch_experiments()