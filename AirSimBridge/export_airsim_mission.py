import os
import csv


class AirSimMissionExporter:
    def __init__(self, scale=5.0, altitude=-10):
        self.scale = scale
        self.altitude = altitude

    def grid_to_airsim(self, row, col):
        airsim_x = row * self.scale
        airsim_y = col * self.scale
        airsim_z = self.altitude
        return airsim_x, airsim_y, airsim_z

    def export(self, drones, filename="logs/airsim_mission_plan.csv"):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        full_path = os.path.join(base_dir, filename)

        os.makedirs(os.path.dirname(full_path), exist_ok=True)

        with open(full_path, "w", newline="") as f:
            writer = csv.writer(f)

            writer.writerow([
                "drone_id",
                "grid_row",
                "grid_col",
                "airsim_x",
                "airsim_y",
                "airsim_z",
                "task_type"
            ])

            for drone in drones:
                for cell in drone.visited_cells:
                    row, col, task_type = cell
                    airsim_x, airsim_y, airsim_z = self.grid_to_airsim(row, col)

                    writer.writerow([
                        drone.drone_id,
                        row,
                        col,
                        airsim_x,
                        airsim_y,
                        airsim_z,
                        task_type
                    ])

        print(f"AirSim mission plan exported to: {full_path}")