import os
import pandas as pd
import matplotlib.pyplot as plt


# Project base directory:
# Run this module from the repository root so relative log paths resolve.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CSV_PATH = os.path.join(BASE_DIR, "logs", "results.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "Visualization", "plots")


def plot_comparison():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Could not find results file: {CSV_PATH}")

    data = pd.read_csv(CSV_PATH)

    print("Loaded CSV file:")
    print(data)

    metrics = [
        "completion_time",
        "path_length",
        "energy",
        "efficiency",
        "collisions"
    ]

    for metric in metrics:
        if metric not in data.columns:
            print(f"Skipping {metric}: column not found.")
            continue

        plt.figure()
        plt.bar(data["planner"], data[metric])
        plt.xlabel("Planner")
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(f"{metric.replace('_', ' ').title()} Comparison")
        plt.xticks(rotation=20)
        plt.tight_layout()

        output_path = os.path.join(PLOTS_DIR, f"{metric}_comparison.png")
        plt.savefig(output_path)
        plt.close()

    print(f"\nPlots saved in: {PLOTS_DIR}")


if __name__ == "__main__":
    plot_comparison()
