import csv
import os
import time


def run_simulation(
        grid,
        drones,
        planner,
        airsim_controller=None,
        use_airsim=False,
        task_delay=0,
        failure_drone_id=None,
        failure_after_completed_cells=None,
        movement_speed_cells_per_second=None,
        simulated_task_delay=0,
        independent_execution=False,
        action_durations=None,
        realtime_scale=1.0,
):
    """Run a mission with either round-based or independent UAV execution."""
    if (
        movement_speed_cells_per_second is not None
        and movement_speed_cells_per_second <= 0
    ):
        raise ValueError("movement_speed_cells_per_second must be positive.")
    if simulated_task_delay < 0:
        raise ValueError("simulated_task_delay cannot be negative.")
    if (failure_drone_id is None) != (failure_after_completed_cells is None):
        raise ValueError(
            "failure_drone_id and failure_after_completed_cells must be "
            "provided together."
        )
    if failure_after_completed_cells is not None:
        if failure_after_completed_cells < 1:
            raise ValueError("failure_after_completed_cells must be positive.")
        if not any(
            drone.drone_id == failure_drone_id for drone in drones
        ):
            raise ValueError(
                f"Failure drone ID {failure_drone_id} is not in the mission."
            )

    if independent_execution:
        if failure_drone_id is not None:
            raise ValueError(
                "Independent execution does not yet support failure injection; "
                "use the dedicated failure-validation runner."
            )
        if task_delay or simulated_task_delay:
            raise ValueError(
                "Use action_durations instead of a shared task delay when "
                "independent_execution is enabled."
            )
        from Experiments.workload_balancing import run_workload_simulation

        return run_workload_simulation(
            grid=grid,
            drones=drones,
            planner=planner,
            airsim_controller=airsim_controller,
            use_airsim=use_airsim,
            action_durations=action_durations,
            realtime_scale=realtime_scale,
        )

    start = time.time()
    collisions = 0
    revisit_count = 0
    simulated_time = 0.0

    max_iterations = grid.rows * grid.cols * 20
    iteration = 0
    airsim_active = use_airsim and airsim_controller is not None
    vehicles_enabled = False
    task_end = None
    completed_cell_count = 0
    failure_injected = False
    failure_wall_time = None
    failure_simulated_time = None
    completed_cells_at_failure = None
    failure_cell = None
    failure_lane = None
    abandoned_cells_at_failure = None
    recovery_time = None
    recovery_simulated_time = None
    recovery_helper_drone = None
    recovery_cell = None

    try:
        if airsim_active:
            airsim_controller.connect()
            if hasattr(airsim_controller, "prepare_presentation"):
                airsim_controller.prepare_presentation(grid, drones)
            airsim_controller.enable_drones(drones)
            vehicles_enabled = True

        while not grid.is_completed() and iteration < max_iterations:
            iteration += 1
            planned_moves = []
            reserved_positions = set()

            for drone in drones:
                if drone.is_frozen:
                    drone.idle_time += 1
                    continue
                if grid.is_completed():
                    break

                move = planner.get_next_move(drone)
                if move is None:
                    drone.idle_time += 1
                    continue
                if move in reserved_positions:
                    collisions += 1
                    drone.idle_time += 1
                    continue

                row, col = move
                if not grid.is_valid_cell(row, col):
                    drone.idle_time += 1
                    continue
                was_visited = grid.is_visited(row, col)
                if was_visited:
                    revisit_count += 1

                reserved_positions.add(move)
                planned_moves.append((drone, row, col, was_visited))

            if not planned_moves:
                print("No valid moves remaining. Stopping simulation.")
                break

            movement_steps = [
                abs(drone.x - row) + abs(drone.y - col)
                for drone, row, col, _ in planned_moves
            ]

            if airsim_active:
                airsim_controller.move_drones_to_cells(
                    [
                        (drone, row, col)
                        for drone, row, col, _ in planned_moves
                    ]
                )

            # Capture the crop before changing its logical state. The camera
            # provides the observation that selects the action. The farm
            # layout CSV supplies the expected action for the perception audit.
            camera_decisions = {}
            unvisited_moves = [
                (drone, row, col, None)
                for drone, row, col, was_visited in planned_moves
                if not was_visited
            ]
            if airsim_active and unvisited_moves:
                decision_records = (
                    airsim_controller.capture_crop_images(unvisited_moves)
                    or []
                )
                for decision in decision_records:
                    action = (
                        decision.get("action")
                        or decision.get("recommended_task")
                        or decision.get("task_type")
                    )
                    if action in grid.ACTION_DURATIONS:
                        key = (
                            decision["drone_id"],
                            decision["row"],
                            decision["column"],
                        )
                        camera_decisions[key] = (
                            action,
                            decision.get("analysis", decision),
                        )

            # Only now are crop and moisture states locally observable.
            completed_moves = []
            action_durations = []
            for drone, row, col, was_visited in planned_moves:
                if was_visited:
                    drone.move_to(row, col)
                    continue

                camera_decision = camera_decisions.get(
                    (drone.drone_id, row, col)
                )
                if camera_decision is None:
                    action, duration, observation = (
                        grid.perform_required_action(row, col)
                    )
                    sensing_summary = (
                        f"crop={observation['crop_status']}, "
                        f"moisture={observation['moisture_level']}"
                    )
                else:
                    action, perception = camera_decision
                    action, duration, observation = (
                        grid.perform_perceived_action(
                            row,
                            col,
                            action,
                            perception=perception,
                        )
                    )
                    sensing_summary = (
                        f"visual={observation['detected_crop_color']}/"
                        f"{observation['detected_crop_state']}, "
                        f"confidence="
                        f"{observation['visual_confidence_percent']:.1f}%"
                    )
                drone.move_to(
                    row,
                    col,
                    task_type=action,
                    action_duration=duration
                )
                completed_moves.append((drone, row, col, action))
                action_durations.append(duration)
                completed_cell_count += 1
                print(
                    f"Drone{drone.drone_id + 1} sensed grid "
                    f"({row}, {col}): {sensing_summary} -> {action}"
                )

            if airsim_active and completed_moves:
                if hasattr(airsim_controller, "show_cell_actions"):
                    airsim_controller.show_cell_actions(
                        completed_moves,
                        duration=max(task_delay, 0.5),
                    )

            if movement_speed_cells_per_second is None:
                round_move_time = (
                    max(movement_steps, default=0) * grid.MOVE_DURATION
                )
            else:
                round_move_time = (
                    max(movement_steps, default=0)
                    / movement_speed_cells_per_second
                )
            round_action_time = max(action_durations, default=0)
            if completed_moves:
                round_action_time += simulated_task_delay
            simulated_time += round_move_time + round_action_time

            if failure_injected and recovery_time is None:
                for drone, row, col, _ in completed_moves:
                    cell_lane = (
                        col if planner.sweep_axis == "column" else row
                    )
                    if (
                        drone.drone_id != failure_drone_id
                        and cell_lane == failure_lane
                    ):
                        recovery_time = time.time() - failure_wall_time
                        recovery_simulated_time = (
                            simulated_time - failure_simulated_time
                        )
                        recovery_helper_drone = drone.drone_id
                        recovery_cell = (row, col)
                        print(
                            f"RECOVERY CONFIRMED: Drone{drone.drone_id + 1} "
                            f"serviced Drone{failure_drone_id + 1}'s "
                            f"abandoned lane at grid ({row}, {col})."
                        )
                        print(
                            f"Recovery time: {recovery_time:.3f} s wall time | "
                            f"{recovery_simulated_time:.3f} s simulated time."
                        )
                        break

            if task_delay > 0:
                print(
                    f"Performing tasks at assigned cells for "
                    f"{task_delay:.1f} seconds..."
                )
                time.sleep(task_delay)

            if (
                failure_drone_id is not None
                and not failure_injected
                and completed_cell_count >= failure_after_completed_cells
            ):
                failed_drone = next(
                    drone
                    for drone in drones
                    if drone.drone_id == failure_drone_id
                )
                failure_injected = True
                failure_wall_time = time.time()
                failure_simulated_time = simulated_time
                completed_cells_at_failure = completed_cell_count
                failure_cell = (failed_drone.x, failed_drone.y)
                failure_lane = failed_drone.committed_lane
                abandoned_cells_at_failure = (
                    len(
                        grid.unexplored_in_lane(
                            failure_lane,
                            planner.sweep_axis,
                        )
                    )
                    if failure_lane is not None
                    else 0
                )
                failed_drone.freeze()

                print("\n===== IN-MISSION FAILURE INJECTED =====")
                print(
                    f"Drone{failure_drone_id + 1} failed after "
                    f"{completed_cell_count} completed cells at grid "
                    f"{failure_cell}; assigned lane: {failure_lane}; "
                    f"unfinished assigned cells: "
                    f"{abandoned_cells_at_failure}."
                )

                if airsim_active and hasattr(
                    airsim_controller, "hold_failed_drone"
                ):
                    airsim_controller.hold_failed_drone(failed_drone)

        task_end = time.time()

    finally:
        if task_end is None:
            task_end = time.time()
        if airsim_active and vehicles_enabled:
            airsim_controller.close(drones)

    end = time.time()
    total_distance = sum(drone.total_distance for drone in drones)
    total_energy = sum(drone.energy for drone in drones)
    total_idle_time = sum(drone.idle_time for drone in drones)

    coverage = grid.coverage_percentage()
    efficiency = coverage / total_distance if total_distance > 0 else 0
    airsim_metrics = {
        "physical_distance_m": 0.0,
        "airsim_collisions": 0,
        "images_captured": 0,
        "camera_controlled_actions": 0,
        "camera_action_mismatches": 0,
        "mean_crop_texture_percent": 0.0,
        "perceived_sparse_cells": 0,
        "perceived_moderate_cells": 0,
        "perceived_dense_cells": 0,
        "landing_completed": None,
        "failed_uav_behavior": None,
        "failed_uav_grounded": False,
    }
    if airsim_active:
        airsim_metrics = airsim_controller.get_airsim_metrics()

    task_counts = {
        task: sum(
            drone.completed_tasks[task] for drone in drones
        )
        for task in ("inspection", "watering", "planting")
    }

    return {
        "planner": planner.__class__.__name__,
        "mode": "AirSim" if use_airsim else "Grid",
        "completion_time": task_end - start,
        "simulated_time": simulated_time,
        "operation_time": end - start,
        "coverage": coverage,
        "path_length": total_distance,
        "physical_distance_m": airsim_metrics["physical_distance_m"],
        "energy": total_energy,
        "collisions": collisions,
        "airsim_collisions": airsim_metrics["airsim_collisions"],
        "images_captured": airsim_metrics["images_captured"],
        "camera_controlled_actions": airsim_metrics.get(
            "camera_controlled_actions", 0
        ),
        "camera_action_mismatches": airsim_metrics.get(
            "camera_action_mismatches", 0
        ),
        "mean_crop_texture_percent": airsim_metrics[
            "mean_crop_texture_percent"
        ],
        "perceived_sparse_cells": airsim_metrics[
            "perceived_sparse_cells"
        ],
        "perceived_moderate_cells": airsim_metrics[
            "perceived_moderate_cells"
        ],
        "perceived_dense_cells": airsim_metrics[
            "perceived_dense_cells"
        ],
        "landing_completed": airsim_metrics.get(
            "landing_completed"
        ),
        "failed_uav_behavior": airsim_metrics.get(
            "failed_uav_behavior"
        ),
        "failed_uav_grounded": airsim_metrics.get(
            "failed_uav_grounded", False
        ),
        "revisit_count": revisit_count,
        "idle_time": total_idle_time,
        "efficiency": efficiency,
        "inspection_tasks": task_counts["inspection"],
        "watering_tasks": task_counts["watering"],
        "planting_tasks": task_counts["planting"],
        "failure_injected": failure_injected,
        "configured_failure_after_cells": failure_after_completed_cells,
        "completed_cells_at_failure": completed_cells_at_failure,
        "failed_drone": (
            failure_drone_id + 1 if failure_injected else None
        ),
        "failure_cell": failure_cell,
        "failure_lane": failure_lane,
        "abandoned_cells_at_failure": abandoned_cells_at_failure,
        "recovery_time": recovery_time,
        "recovery_simulated_time": recovery_simulated_time,
        "recovery_helper_drone": (
            recovery_helper_drone + 1
            if recovery_helper_drone is not None else None
        ),
        "recovery_cell": recovery_cell,
        "movement_speed_cells_per_second": (
            movement_speed_cells_per_second
        ),
        "simulated_task_delay": simulated_task_delay,
    }


def save_results(all_results, filename="logs/results.csv"):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_path = os.path.join(base_dir, filename)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)

    with open(full_path, "w", newline="") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=all_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_results)

    print(f"Results saved to: {full_path}")
