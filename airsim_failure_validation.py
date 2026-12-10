from AirSimBridge.airsim_controller import AirSimController
from Environment.drone import Drone
from Environment.grid import Grid
from Experiments.run_experiments import run_simulation
from Planners.lp_planner import LPPlanner


FARM_ROWS = 6
SCAN_STATIONS_PER_ROW = 12
FAILED_DRONE_ID = 2


def create_failure_environment():
    grid = Grid(
        rows=FARM_ROWS,
        cols=SCAN_STATIONS_PER_ROW,
        task_mode="mixed",
        obstacle_rate=0.0,
    )
    drones = [
        Drone(drone_id=0, x=0, y=0),
        Drone(drone_id=1, x=1, y=0),
        Drone(drone_id=2, x=2, y=0),
    ]

    # Drone3 still takes off and lands so the full fleet safety sequence is
    # tested, but the planner gives it no coverage commands.
    drones[FAILED_DRONE_ID].freeze()
    return grid, drones


def main():
    grid, drones = create_failure_environment()
    planner = LPPlanner(grid, drones, sweep_axis="row")

    controller = AirSimController(
        altitude=-5,
        velocity=2,
        row_spacing=2,
        column_spacing=5,
        scan_start_y=1.5,
        require_saved_scan_points=True,
    )

    expected_images = FARM_ROWS * SCAN_STATIONS_PER_ROW
    print("Starting LPPlanner AirSim single-UAV failure validation.")
    print(
        "Drone3 is logically frozen: it will take off and hold near its "
        "launch pad, but it will receive no crop-coverage commands."
    )
    print(
        "Drone1 and Drone2 must cooperatively cover all "
        f"{FARM_ROWS} rows and capture {expected_images} images."
    )

    try:
        results = run_simulation(
            grid=grid,
            drones=drones,
            planner=planner,
            airsim_controller=controller,
            use_airsim=True,
            task_delay=1.5,
        )
    except Exception as error:
        print(f"Failure-recovery mission error: {error}")
        raise

    print("\n===== FAILURE-RECOVERY VALIDATION RESULTS =====")
    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nDrone paths:")
    for drone in drones:
        status = "FROZEN" if drone.is_frozen else "ACTIVE"
        print(f"Drone{drone.drone_id + 1} ({status}): {drone.path}")


if __name__ == "__main__":
    main()
