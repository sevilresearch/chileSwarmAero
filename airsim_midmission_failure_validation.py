import argparse
from pathlib import Path

from AirSimBridge.airsim_controller import AirSimController
from Environment.drone import Drone
from Environment.grid import Grid
from Experiments.run_experiments import run_simulation
from Experiments.airsim_results import append_airsim_validation_result
from Experiments.final_airsim_experiment_status import write_status
from Experiments.failure_timing_experiments import failure_threshold
from Experiments.perception_evaluation import evaluate_perception
from Planners.lp_planner import LPPlanner


FARM_ROWS = 6
SCAN_STATIONS_PER_ROW = 12
FAILED_DRONE_ID = 2
FARM_SEED = 20260906
FAILURE_TIMINGS = {
    "early": 0.10,
    "middle": 0.50,
    "late": 0.80,
}
UNREAL_GROUND_TRUTH = (
    Path.home()
    / "Cosys-AirSim/Unreal/Environments/Blocks/Content/Python"
    / "presentation_crop_layout.csv"
)


def failure_threshold_for_timing(timing):
    """Use the same 10/50/80% timing definitions as the grid study."""
    try:
        fraction = FAILURE_TIMINGS[timing]
    except KeyError as error:
        raise ValueError(
            f"Unknown failure timing {timing!r}; choose "
            f"{', '.join(FAILURE_TIMINGS)}."
        ) from error
    total_cells = FARM_ROWS * SCAN_STATIONS_PER_ROW
    return failure_threshold(total_cells, fraction)


def create_environment():
    grid = Grid(
        rows=FARM_ROWS,
        cols=SCAN_STATIONS_PER_ROW,
        task_mode="mixed",
        obstacle_rate=0.0,
        seed=FARM_SEED,
    )
    drones = [
        Drone(drone_id=0, x=0, y=0),
        Drone(drone_id=1, x=1, y=0),
        Drone(drone_id=2, x=2, y=0),
    ]
    return grid, drones


def run_failure_validation(timing="middle"):
    grid, drones = create_environment()
    failure_fraction = FAILURE_TIMINGS[timing]
    failure_after_completed_cells = failure_threshold_for_timing(timing)
    planner = LPPlanner(grid, drones, sweep_axis="row")
    controller = AirSimController(
        altitude=-3,
        velocity=2,
        row_spacing=2,
        column_spacing=5,
        scan_start_y=1.5,
        presentation_mode=True,
        hide_screen_messages=True,
        spawn_presentation_crops=False,
        show_camera_preview=True,
        camera_preview_topmost=True,
        require_saved_scan_points=True,
        failed_uav_behavior="controlled_descent",
        failed_uav_ground_z=-0.35,
        failed_uav_descent_velocity=0.75,
    )

    expected_images = FARM_ROWS * SCAN_STATIONS_PER_ROW
    print(
        f"Starting LPPlanner AirSim {timing}-mission failure validation "
        f"at {failure_fraction:.0%} progress."
    )
    print(
        f"Drone3 will fail after {failure_after_completed_cells} total "
        "completed cells, descend at its field position, and disarm."
    )
    print(
        "Drone1 and Drone2 must redistribute all remaining work and capture "
        f"all {expected_images} unique cell images. If Drone3 leaves its "
        "assigned row unfinished, a helper must recover those cells."
    )
    print(
        "Each downward-camera classification will select the mission action: "
        "red=inspection, yellow=watering, green=planting."
    )

    results = run_simulation(
        grid=grid,
        drones=drones,
        planner=planner,
        airsim_controller=controller,
        use_airsim=True,
        task_delay=1.5,
        failure_drone_id=FAILED_DRONE_ID,
        failure_after_completed_cells=failure_after_completed_cells,
    )

    print(
        f"\n===== {timing.upper()}-MISSION FAILURE "
        "VALIDATION RESULTS ====="
    )
    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nDrone paths:")
    for drone in drones:
        status = "FAILED" if drone.is_frozen else "ACTIVE"
        print(f"Drone{drone.drone_id + 1} ({status}): {drone.path}")

    if not results["failure_injected"]:
        raise RuntimeError("The configured failure was not injected.")
    abandoned_cells = results["abandoned_cells_at_failure"]
    if abandoned_cells > 0 and results["recovery_time"] is None:
        raise RuntimeError(
            "Drone3 left unfinished cells, but no helper response was "
            "detected after the failure."
        )
    if abandoned_cells == 0:
        print(
            "Drone3 completed its assigned row before failing; no direct "
            "abandoned-row takeover was required. Post-failure workload "
            "redistribution was validated instead."
        )
    if results["coverage"] < 100.0:
        raise RuntimeError("The active UAVs did not recover full coverage.")
    if results["images_captured"] != expected_images:
        raise RuntimeError(
            f"Expected {expected_images} images, but captured "
            f"{results['images_captured']}."
        )
    if results["camera_controlled_actions"] != expected_images:
        raise RuntimeError(
            "Not every crop scan produced a camera-controlled action: "
            f"{results['camera_controlled_actions']}/{expected_images}."
        )
    if results["camera_action_mismatches"] != 0:
        raise RuntimeError(
            "One or more performed actions disagreed with the downward "
            "camera recommendation."
        )
    perception_action_pairs = (
        ("inspection_tasks", "perceived_dense_cells"),
        ("watering_tasks", "perceived_moderate_cells"),
        ("planting_tasks", "perceived_sparse_cells"),
    )
    for action_key, perception_key in perception_action_pairs:
        if results[action_key] != results[perception_key]:
            raise RuntimeError(
                "Camera-driven task synchronization failed: "
                f"{action_key}={results[action_key]}, "
                f"{perception_key}={results[perception_key]}."
            )
    if results["airsim_collisions"] != 0:
        raise RuntimeError("AirSim reported a collision during recovery.")
    if results["failed_uav_behavior"] != "controlled_descent":
        raise RuntimeError("The failed UAV did not use controlled descent.")
    if results["failed_uav_grounded"] is not True:
        raise RuntimeError("The failed UAV was not grounded and disarmed.")
    if results["landing_completed"] is not True:
        raise RuntimeError(
            "Coverage recovered, but the fleet did not complete landing."
        )

    evaluation = evaluate_perception(
        UNREAL_GROUND_TRUTH,
        controller.mission_perception_log_path,
        grid_shape=(FARM_ROWS, SCAN_STATIONS_PER_ROW),
    )
    if evaluation["summary"]["task_accuracy"] != 1.0:
        raise RuntimeError(
            "Failure-recovery camera predictions did not match the "
            "independent Unreal construction manifest."
        )

    append_airsim_validation_result(
        results,
        mission_id=controller.mission_id,
        scenario=f"{timing}_single_uav_failure",
        validation_passed=True,
        rows=FARM_ROWS,
        columns=SCAN_STATIONS_PER_ROW,
        drone_count=len(drones),
        task_mode="mixed",
        seed=FARM_SEED,
        controller=controller,
        failure_after_completed_cells=failure_after_completed_cells,
    )
    write_status()

    print(
        "Independent perception evaluation: "
        f"{evaluation['output_directory']}"
    )
    print(f"\n{timing.upper()}-MISSION FAILURE RECOVERY: PASS")
    return results


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Validate LP helper recovery after an early, middle, or late "
            "AirSim UAV failure."
        )
    )
    parser.add_argument(
        "--timing",
        choices=tuple(FAILURE_TIMINGS),
        default="middle",
        help="Failure stage; default: middle.",
    )
    args = parser.parse_args()
    run_failure_validation(args.timing)


if __name__ == "__main__":
    main()
