"""Controlled AirSim comparison of PCP waiting and LP helper behavior."""

from pathlib import Path

from AirSimBridge.airsim_controller import AirSimController
from Environment.drone import Drone
from Environment.grid import Grid
from Experiments.workload_balancing import (
    ACTION_SERVICE_DURATIONS,
    append_workload_result,
    configure_workload_demo_grid,
    run_workload_simulation,
)
from Planners.pcp_planner import PCPPlanner
from Planners.workload_balancing_lp_planner import (
    WorkloadBalancingLPPlanner,
)


FARM_ROWS = 6
ACTIVE_DEMO_ROWS = 6
# Both algorithms must receive the same controlled workload so their service
# makespans and visible waiting/helper behavior can be compared directly.
PCP_STATIONS_PER_ROW = 4
LP_STATIONS_PER_ROW = 4
NUMBER_OF_DRONES = 3
RESULT_PATH = Path(__file__).resolve().parent / "logs" / (
    "workload_balancing_validation.csv"
)


def create_workload_environment(stations_per_row=PCP_STATIONS_PER_ROW):
    grid = Grid(
        rows=FARM_ROWS,
        cols=stations_per_row,
        task_mode="uniform",
        obstacle_rate=0.0,
        seed=20261025,
    )
    task_counts = configure_workload_demo_grid(
        grid,
        active_rows=ACTIVE_DEMO_ROWS,
        mark_inactive_rows=True,
    )
    drones = [
        Drone(drone_id=0, x=0, y=0),
        Drone(drone_id=1, x=1, y=0),
        Drone(drone_id=2, x=2, y=0),
    ]
    return grid, drones, task_counts


def run_validation(planner_name):
    planner_name = planner_name.lower()
    if planner_name not in ("lp", "pcp"):
        raise ValueError("planner_name must be 'lp' or 'pcp'.")

    stations_per_row = (
        LP_STATIONS_PER_ROW
        if planner_name == "lp"
        else PCP_STATIONS_PER_ROW
    )
    expected_images = ACTIVE_DEMO_ROWS * stations_per_row
    grid, drones, expected_tasks = create_workload_environment(
        stations_per_row=stations_per_row,
    )
    if planner_name == "lp":
        planner = WorkloadBalancingLPPlanner(
            grid,
            drones,
            sweep_axis="row",
            action_durations=ACTION_SERVICE_DURATIONS,
        )
    else:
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
        # Adjacent crop rows are 2 m apart and were validated for concurrent
        # scanning. Disable the controller's generic 2.5 m target-staggering
        # guard so all three workload-demo UAVs can start and advance
        # independently. Elevated row transfers remain enabled below.
        minimum_uav_separation_m=0.0,
        row_transfer_altitude=-6,
    )

    algorithm_label = "LP WITH HELPER" if planner_name == "lp" else "PCP"
    print(
        f"Starting controlled {algorithm_label} unequal-workload AirSim "
        "demonstration."
    )
    print(
        f"Controlled mission size: {ACTIVE_DEMO_ROWS} rows x "
        f"{stations_per_row} stations ({expected_images} crop scans)."
    )
    print(
        "Active rows 1 and 4 = inspection (10 s); rows 2 and 5 = "
        "watering (30 s); rows 3 and 6 = planting (50 s)."
    )
    print(
        "The activity clock begins after alignment and camera capture, when "
        "the colored vertical crop line appears."
    )
    print(
        "Each UAV departs for its next station as soon as its own colored "
        "activity marker expires; it does not wait for the other UAVs."
    )
    if planner_name == "lp":
        print(
            "Expected behavior: each UAV completes its own row in the active "
            "three-row batch. Early finishers then help the next unfinished "
            "row from its opposite end; Rows 4-6 start only after Rows 1-3 "
            "are complete."
        )
    else:
        print(
            "Expected behavior: each UAV keeps its two fixed rows; Drone1 "
            "finishes early and waits."
        )

    results = run_workload_simulation(
        grid=grid,
        drones=drones,
        planner=planner,
        airsim_controller=controller,
        use_airsim=True,
        action_durations=ACTION_SERVICE_DURATIONS,
        realtime_scale=1.0,
    )

    expected_common = (
        results["coverage"] == 100.0
        and results["images_captured"] == expected_images
        and results["camera_controlled_actions"] == expected_images
        and results["camera_action_mismatches"] == 0
        and results["inspection_tasks"] == expected_tasks["inspection"]
        and results["watering_tasks"] == expected_tasks["watering"]
        and results["planting_tasks"] == expected_tasks["planting"]
        and results["revisit_count"] == 0
        and results["collisions"] == 0
        and results["airsim_collisions"] == 0
        and results["landing_completed"] is True
    )
    if planner_name == "lp":
        opposite_end_help_observed = any(
            event.get("helper_drone_id") == 0
            and event.get("donor_drone_id") == 1
            and event.get("lane") == 1
            and event.get("entry_station") == stations_per_row
            and event.get("shared_active_lane") is True
            for event in results["transfer_events"]
        )
        planner_specific = (
            results["workload_transfer_count"] >= 1
            and results["helper_cells_completed"] >= 1
            and opposite_end_help_observed
        )
    else:
        planner_specific = (
            results["workload_transfer_count"] == 0
            and results["helper_cells_completed"] == 0
        )

    results["scenario"] = "controlled_unequal_workload"
    results["algorithm"] = planner_name.upper()
    results["validation_passed"] = expected_common and planner_specific
    append_workload_result(results, RESULT_PATH)

    print("\n===== UNEQUAL-WORKLOAD VALIDATION RESULTS =====")
    for key, value in results.items():
        print(f"{key}: {value}")

    if not results["validation_passed"]:
        raise RuntimeError(
            f"{algorithm_label} unequal-workload validation failed one or "
            "more coverage, perception, workload, collision, or landing "
            "checks."
        )

    print(f"\nResults appended to: {RESULT_PATH}")
    print(f"{algorithm_label} UNEQUAL-WORKLOAD VALIDATION: PASS")
    return results
