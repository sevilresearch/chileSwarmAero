from Environment.grid import Grid
from Environment.drone import Drone
from Planners.lp_planner import LPPlanner
from Experiments.run_experiments import run_simulation
from AirSimBridge.airsim_controller import AirSimController


def create_validation_environment():
    grid = Grid(
        rows=3,
        cols=12,
        task_mode="mixed",
        obstacle_rate=0.0
    )

    drones = [
        Drone(0, 0, 0),
        Drone(1, 1, 0),
        Drone(2, 2, 0)
    ]

    return grid, drones


def main():
    grid, drones = create_validation_environment()
    # The Unreal farm's logical rows are its long physical crop lanes.
    # This is the paper's lane-sweep algorithm rotated to match the level.
    planner = LPPlanner(grid, drones, sweep_axis="row")

    controller = AirSimController(
        altitude=-5,
        velocity=2,
        row_spacing=2,
        # The measured farm extends from world Y=-1 m to Y=59 m. At 5 m
        # altitude and 70-degree FOV, 5 m station spacing gives overlapping
        # image coverage along the full crop row.
        column_spacing=5,
        scan_start_y=1.5,
        require_saved_scan_points=True,
    )

    print("Starting 3×12 LPPlanner AirSim full-row crop-scan mission.")

    try:
        results = run_simulation(
            grid=grid,
            drones=drones,
            planner=planner,
            airsim_controller=controller,
            use_airsim=True,
            task_delay=1.5
        )

    except Exception as error:
        print(f"Mission error: {error}")
        raise

    print("\n===== VALIDATION RESULTS =====")

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nDrone paths:")

    for drone in drones:
        print(f"Drone{drone.drone_id + 1}: {drone.path}")


if __name__ == "__main__":
    main()
