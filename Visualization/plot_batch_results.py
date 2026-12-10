import pandas as pd
import matplotlib.pyplot as plt
import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv_file = os.path.join(BASE_DIR, "logs", "batch_results.csv")
plot_dir = os.path.join(BASE_DIR, "Visualization", "plots")

os.makedirs(plot_dir, exist_ok=True)


def load_data():
    return pd.read_csv(csv_file)


def plot_efficiency_vs_drones(data):
    plt.figure(figsize=(8, 5))
    grouped = data.groupby(["num_drones", "planner"])["efficiency"].mean().unstack()

    for planner in grouped.columns:
        plt.plot(grouped.index, grouped[planner], marker="o", label=planner)

    plt.xlabel("Number of Drones")
    plt.ylabel("Average Efficiency")
    plt.title("Efficiency vs Number of Drones")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "efficiency_vs_drones.png"))
    plt.close()


def plot_energy_vs_planner(data):
    plt.figure(figsize=(8, 5))
    grouped = data.groupby("planner")["energy"].mean()

    grouped.plot(kind="bar")

    plt.ylabel("Average Energy")
    plt.title("Energy Comparison")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "energy_vs_planner.png"))
    plt.close()


def plot_path_vs_obstacles(data):
    plt.figure(figsize=(8, 5))
    grouped = data.groupby(["obstacle_rate", "planner"])["path_length"].mean().unstack()

    for planner in grouped.columns:
        plt.plot(grouped.index, grouped[planner], marker="o", label=planner)

    plt.xlabel("Obstacle Rate")
    plt.ylabel("Average Path Length")
    plt.title("Path Length vs Obstacle Rate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "path_vs_obstacles.png"))
    plt.close()


def plot_completion_time(data):
    plt.figure(figsize=(8, 5))
    grouped = data.groupby("planner")["completion_time"].mean()

    grouped.plot(kind="bar")

    plt.ylabel("Average Completion Time")
    plt.title("Completion Time Comparison")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "completion_time.png"))
    plt.close()


def main():
    data = load_data()

    plot_efficiency_vs_drones(data)
    plot_energy_vs_planner(data)
    plot_path_vs_obstacles(data)
    plot_completion_time(data)

    print(f"Plots saved in: {plot_dir}")


if __name__ == "__main__":
    main()