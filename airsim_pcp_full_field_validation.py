from AirSimBridge.airsim_controller import AirSimController
from Environment.drone import Drone
from Environment.grid import Grid
from Experiments.airsim_results import append_airsim_validation_result
from Experiments.final_airsim_experiment_status import write_status
from Experiments.perception_evaluation import evaluate_perception
from Experiments.run_experiments import run_simulation
from Experiments.workload_balancing import (
    FULL_FIELD_ACTION_DURATIONS,
    append_workload_result,
)
from Planners.pcp_planner import PCPPlanner
from pathlib import Path


FARM_ROWS = 15
SCAN_STATIONS_PER_ROW = 12
NUMBER_OF_DRONES = 3
FARM_SEED = 20260913
FULL_FIELD_WORKLOAD_RESULTS = Path(__file__).resolve().parent / "logs" / (
    "full_field_workload_validation.csv"
)
UNREAL_GROUND_TRUTH = (
    Path.home()
    / "Cosys-AirSim/Unreal/Environments/Blocks/Content/Python"
    / "presentation_crop_layout.csv"
)


def create_full_field_environment():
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


def main():
    grid, drones = create_full_field_environment()

    # PCP permanently assigns every third crop row to each UAV. Unlike LP,
    # it cannot reassign an unavailable UAV's rows to a helper.
    planner = PCPPlanner(grid, drones, sweep_axis="row")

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
        # PCP already keeps every UAV in its own fixed parallel row. The
        # controlled PCP workload demonstration validated concurrent adjacent
        # lanes, so do not serialize full-field scan targets 2.5 m apart.
        minimum_uav_separation_m=0.0,
        # Mixed full-field runs are long enough for small hover drift to build.
        # A slightly stronger correction gain gives comfortable margin below
        # the strict 0.20 m crop-centering requirement without relaxing it.
        alignment_proportional_gain=0.30,
        alignment_correction_attempts=10,
        row_transfer_altitude=-6,
    )

    expected_images = FARM_ROWS * SCAN_STATIONS_PER_ROW
    print(
        f"Starting {FARM_ROWS}x{SCAN_STATIONS_PER_ROW} PCPPlanner "
        "AirSim full-field crop-scan mission."
    )
    print(
        f"{NUMBER_OF_DRONES} drones must capture exactly "
        f"{expected_images} unique cell images."
    )
    print(
        "Fixed PCP assignments: Drone1 rows 1, 4, 7, 10, 13; "
        "Drone2 rows 2, 5, 8, 11, 14; "
        "Drone3 rows 3, 6, 9, 12, 15."
    )
    print(
        "Each downward-camera classification will select the mission action: "
        "red=inspection, yellow=watering, green=planting."
    )
    print(
        "Independent activity durations after alignment and capture: "
        f"inspection={FULL_FIELD_ACTION_DURATIONS['inspection']:g}s, "
        f"watering={FULL_FIELD_ACTION_DURATIONS['watering']:g}s, "
        f"planting={FULL_FIELD_ACTION_DURATIONS['planting']:g}s."
    )
    print(
        "PCP preserves fixed lane ownership: each UAV advances independently, "
        "but an early finisher waits instead of taking another UAV's crops."
    )

    try:
        results = run_simulation(
            grid=grid,
            drones=drones,
            planner=planner,
            airsim_controller=controller,
            use_airsim=True,
            independent_execution=True,
            action_durations=FULL_FIELD_ACTION_DURATIONS,
            realtime_scale=1.0,
        )
    except Exception as error:
        print(f"PCP full-field mission error: {error}")
        raise

    print("\n===== PCP FULL-FIELD VALIDATION RESULTS =====")
    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nDrone paths:")
    for drone in drones:
        print(f"Drone{drone.drone_id + 1}: {drone.path}")

    passed = (
        results["coverage"] == 100.0
        and results["images_captured"] == expected_images
        and results["camera_controlled_actions"] == expected_images
        and results["camera_action_mismatches"] == 0
        and results["inspection_tasks"]
        == results["perceived_dense_cells"]
        and results["watering_tasks"]
        == results["perceived_moderate_cells"]
        and results["planting_tasks"]
        == results["perceived_sparse_cells"]
        and results["airsim_collisions"] == 0
        and results["collisions"] == 0
        and results["revisit_count"] == 0
        and results["workload_transfer_count"] == 0
        and results["helper_cells_completed"] == 0
        and results["landing_completed"] is True
    )
    if not passed:
        raise RuntimeError(
            "PCP full-field validation failed one or more coverage, "
            "perception, action-synchronization, collision, or landing "
            "checks."
        )

    evaluation = evaluate_perception(
        UNREAL_GROUND_TRUTH,
        controller.mission_perception_log_path,
    )
    if evaluation["summary"]["task_accuracy"] != 1.0:
        raise RuntimeError(
            "PCP camera predictions did not match the independent Unreal "
            "construction manifest."
        )

    append_airsim_validation_result(
        results,
        mission_id=controller.mission_id,
        scenario="unequal_workload_full_field",
        validation_passed=True,
        rows=FARM_ROWS,
        columns=SCAN_STATIONS_PER_ROW,
        drone_count=NUMBER_OF_DRONES,
        task_mode="mixed",
        seed=FARM_SEED,
        controller=controller,
    )
    append_workload_result(results, FULL_FIELD_WORKLOAD_RESULTS)
    write_status()

    print(
        "Per-mission perception table: "
        f"{controller.mission_perception_log_path}"
    )
    print(
        "Independent perception evaluation: "
        f"{evaluation['output_directory']}"
    )
    print(f"Workload result table: {FULL_FIELD_WORKLOAD_RESULTS}")
    print("\nPCP FULL-FIELD UNEQUAL-WORKLOAD VALIDATION: PASS")


if __name__ == "__main__":
    main()
