import csv
from pathlib import Path


TASK_VISUAL_PROFILES = {
    "inspection": {
        "crop_state": "mature_healthy_crop",
        "cluster_size": 1,
        "crop_scale": 1.5,
        "marker_color": "green",
    },
    "watering": {
        "crop_state": "medium_stressed_crop",
        "cluster_size": 1,
        "crop_scale": 1.1,
        "marker_color": "blue",
    },
    "planting": {
        "crop_state": "young_seedling",
        "cluster_size": 1,
        "crop_scale": 0.6,
        "marker_color": "orange",
    },
}


def build_crop_layout(grid, controller):
    """Describe every logical crop station in Unreal world coordinates."""
    records = []

    for row in range(grid.rows):
        for col in range(grid.cols):
            world_x, world_y, world_z = controller.grid_to_world(row, col)
            task_type = grid.get_task(row, col)
            profile = TASK_VISUAL_PROFILES[task_type]

            records.append({
                "row": row,
                "row_label": row + 1,
                "column": col,
                "station_label": col + 1,
                "world_x_m": world_x,
                "world_y_m": world_y,
                "flight_altitude_ned_m": world_z,
                "crop_status": grid.crop_status[row][col],
                "moisture_level": grid.moisture_level[row][col],
                "task_type": task_type,
                **profile,
            })

    return records


def export_crop_layout(grid, controller, output_path):
    """Save the Unreal crop-placement plan as a reproducible CSV file."""
    records = build_crop_layout(grid, controller)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    return output_path
