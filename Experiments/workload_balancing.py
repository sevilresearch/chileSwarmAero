import csv
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ACTION_SERVICE_DURATIONS = {
    # Presentation scale: ten wall-clock seconds represent one illustrative
    # minute from the advisor's 1/3/5-minute workload example.
    "inspection": 10.0,
    "watering": 30.0,
    "planting": 50.0,
}

# Scaled full-field profile.  The 1:3:5 ratio represents the advisor's
# inspection/planting/watering workload example while keeping a 180-station
# AirSim mission practical to run and record.
FULL_FIELD_ACTION_DURATIONS = {
    "inspection": 1.0,
    "watering": 3.0,
    "planting": 5.0,
}

WORKLOAD_ROW_ACTIONS = (
    "inspection",
    "watering",
    "planting",
)


def configure_workload_demo_grid(
        grid,
        active_rows=6,
        mark_inactive_rows=True,
):
    """Create the controlled unequal-workload crop pattern."""
    if not 1 <= active_rows <= grid.rows:
        raise ValueError("active_rows must be between 1 and grid.rows.")

    for row in range(grid.rows):
        action = WORKLOAD_ROW_ACTIONS[row % len(WORKLOAD_ROW_ACTIONS)]
        crop_status, moisture_level = grid.ACTION_STATES[action]
        for col in range(grid.cols):
            grid.crop_status[row][col] = crop_status
            grid.moisture_level[row][col] = moisture_level
            grid.tasks[row][col] = action
            grid.cells[row][col] = (
                -1
                if mark_inactive_rows and row >= active_rows
                else 0
            )

    grid.observations.clear()
    grid.completed_actions.clear()
    return {
        action: sum(
            1
            for row in range(active_rows)
            for col in range(grid.cols)
            if grid.tasks[row][col] == action
        )
        for action in WORKLOAD_ROW_ACTIONS
    }


def _default_airsim_metrics():
    return {
        "physical_distance_m": 0.0,
        "airsim_collisions": 0,
        "images_captured": 0,
        "camera_controlled_actions": 0,
        "camera_action_mismatches": 0,
        "landing_completed": None,
    }


def _write_service_events(events, output_path):
    if not events:
        return None
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=events[0].keys())
        writer.writeheader()
        writer.writerows(events)
    return output_path


def append_workload_result(result, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    flat = {
        key: value
        for key, value in result.items()
        if not isinstance(value, (dict, list, tuple))
    }
    for key, values in result.items():
        if isinstance(values, dict):
            for nested_key, value in values.items():
                flat[f"{key}_{nested_key}"] = value
    write_header = not output_path.exists() or output_path.stat().st_size == 0
    with output_path.open("a", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=flat.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(flat)
    return output_path


def _execute_independent_air_cycle(
        worker_controller,
        drone,
        row,
        col,
        expected_task,
        was_visited,
        row_transfer_barrier=None,
):
    """Move, center, and capture one UAV using its private AirSim client."""
    if row_transfer_barrier is None:
        worker_controller.move_drones_to_cells([(drone, row, col)])
    else:
        worker_controller.move_drones_to_cells(
            [(drone, row, col)],
            row_transfer_barrier=row_transfer_barrier,
        )
    if was_visited:
        return []
    return worker_controller.capture_crop_images([
        (drone, row, col, expected_task)
    ]) or []


def _targets_violate_separation(first, second, airsim_controller):
    """Return whether two scan targets are too close for simultaneous use."""
    row_spacing = float(getattr(airsim_controller, "row_spacing", 2.0))
    column_spacing = float(
        getattr(airsim_controller, "column_spacing", 5.0)
    )
    minimum_separation = float(
        getattr(airsim_controller, "minimum_uav_separation_m", 2.5)
    )
    row_delta = abs(first[0] - second[0]) * row_spacing
    column_delta = abs(first[1] - second[1]) * column_spacing
    return math.hypot(row_delta, column_delta) < minimum_separation


def _run_parallel_airsim_workload(
        grid,
        drones,
        planner,
        airsim_controller,
        durations,
        realtime_scale,
):
    """Run truly independent physical cycles for the AirSim UAVs.

    Movement and image capture are blocking AirSim operations.  Giving every
    UAV its own one-thread worker and RPC client prevents a slow watering or
    planting vehicle from blocking a faster inspection vehicle's next
    dispatch.  Planning and grid updates remain on this main thread so target
    reservations and helper transfers stay deterministic and collision-safe.
    """
    service_time = {drone.drone_id: 0.0 for drone in drones}
    last_action_finish = {drone.drone_id: 0.0 for drone in drones}
    action_counts = {
        drone.drone_id: {
            "inspection": 0,
            "watering": 0,
            "planting": 0,
        }
        for drone in drones
    }
    helper_cells = {drone.drone_id: 0 for drone in drones}
    service_events = []
    transfer_events = []
    waiting_announced = set()
    safety_waiting_announced = set()
    service_deadlines = {}
    service_jobs = {}
    in_flight = {}
    reserved_targets = set()
    executors = {}
    workers = {}
    collisions = 0
    safety_deferrals = 0
    revisit_count = 0
    dispatch_count = 0
    max_dispatches = max(100, grid.rows * grid.cols * 3)
    vehicles_enabled = False
    start_wall_time = time.time()

    try:
        airsim_controller.connect()
        if hasattr(airsim_controller, "prepare_presentation"):
            airsim_controller.prepare_presentation(grid, drones)
        airsim_controller.enable_drones(drones)
        vehicles_enabled = True

        # One permanent executor per UAV guarantees that its private AirSim
        # client is always used from the same thread.
        for drone in drones:
            executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"Drone{drone.drone_id + 1}AirSim",
            )
            executors[drone.drone_id] = executor
            workers[drone.drone_id] = executor.submit(
                airsim_controller.create_parallel_worker,
                drone,
            ).result()
        print(
            "Independent per-UAV AirSim scheduler enabled: each drone will "
            "move as soon as its own activity timer expires."
        )
        minimum_separation = float(
            getattr(airsim_controller, "minimum_uav_separation_m", 2.5)
        )
        if minimum_separation > 0:
            print(
                "Physical target-separation guard enabled: scan targets "
                f"closer than {minimum_separation:g} m will be staggered."
            )
        else:
            print(
                "Physical target-separation hold disabled: parallel lanes "
                "may scan concurrently."
            )

        while True:
            wall_now = time.monotonic()

            # Accept every independently completed arrival/capture without
            # waiting for the other UAVs' movement futures.
            for drone_id, flight in list(in_flight.items()):
                future = flight["future"]
                if not future.done():
                    continue

                decisions = future.result()
                del in_flight[drone_id]
                drone = flight["drone"]
                row = flight["row"]
                col = flight["col"]
                was_visited = flight["was_visited"]

                if was_visited:
                    reserved_targets.discard((row, col))
                    drone.move_to(row, col)
                    continue

                camera_decision = None
                for decision in decisions:
                    if (
                            decision.get("drone_id") == drone.drone_id
                            and decision.get("row") == row
                            and decision.get("column") == col
                    ):
                        camera_decision = decision
                        break

                if camera_decision is None:
                    action, _, observation = grid.perform_required_action(
                        row,
                        col,
                    )
                else:
                    analysis = camera_decision.get(
                        "analysis",
                        camera_decision,
                    )
                    action = (
                        analysis.get("recommended_task")
                        or camera_decision.get("recommended_task")
                        or camera_decision.get("action")
                        or camera_decision.get("task_type")
                    )
                    action, _, observation = grid.perform_perceived_action(
                        row,
                        col,
                        action,
                        perception=analysis,
                    )

                    preview_image = camera_decision.get(
                        "preview_image_data"
                    )
                    if preview_image is not None and hasattr(
                            airsim_controller,
                            "_update_camera_preview",
                    ):
                        airsim_controller._update_camera_preview(
                            preview_image,
                            camera_decision.get(
                                "vehicle_name",
                                f"Drone{drone.drone_id + 1}",
                            ),
                            row,
                            col,
                            action,
                            analysis,
                        )

                duration = float(durations[action])
                drone.move_to(
                    row,
                    col,
                    task_type=action,
                    action_duration=duration,
                )
                simulated_start = service_time[drone.drone_id]
                finish_time = simulated_start + duration
                last_action_finish[drone.drone_id] = finish_time
                service_time[drone.drone_id] += duration
                service_deadlines[drone.drone_id] = (
                    time.monotonic() + duration * realtime_scale
                )
                service_jobs[drone.drone_id] = {
                    "drone": drone,
                    "row": row,
                    "col": col,
                    "action": action,
                    "helper_mode": bool(drone.helper_mode),
                }
                action_counts[drone.drone_id][action] += 1
                if drone.helper_mode:
                    helper_cells[drone.drone_id] += 1
                service_events.append({
                    "simulated_start_seconds": simulated_start,
                    "simulated_finish_seconds": finish_time,
                    "drone": f"Drone{drone.drone_id + 1}",
                    "row": row + 1,
                    "station": col + 1,
                    "action": action,
                    "service_duration_seconds": duration,
                    "helper_mode": drone.helper_mode,
                    "nominal_owner": (
                        f"Drone{row % len(drones) + 1}"
                        if planner.sweep_axis == "row"
                        else ""
                    ),
                    "observation_source": observation.get(
                        "observation_source",
                        "grid_state",
                    ),
                })
                print(
                    f"Drone{drone.drone_id + 1} begins {action} at "
                    f"R{row + 1} S{col + 1} for {duration:.1f} s"
                    + (" [HELPER]" if drone.helper_mode else "")
                )
                if hasattr(airsim_controller, "show_cell_actions"):
                    airsim_controller.show_cell_actions(
                        [(drone, row, col, action)],
                        action_durations=durations,
                    )

            # Each service timer expires independently.  As soon as one UAV
            # becomes ready it can be planned and dispatched below, even if
            # another UAV is moving, scanning, or still performing an action.
            wall_now = time.monotonic()
            for drone_id, deadline in list(service_deadlines.items()):
                if deadline <= wall_now + 1e-9:
                    del service_deadlines[drone_id]
                    completed_job = service_jobs.pop(drone_id, None)
                    if completed_job is not None:
                        reserved_targets.discard((
                            completed_job["row"],
                            completed_job["col"],
                        ))
                    if completed_job is not None and hasattr(
                            airsim_controller,
                            "show_cell_completed",
                    ):
                        airsim_controller.show_cell_completed(**completed_job)

            if (
                    grid.is_completed()
                    and not in_flight
                    and not service_deadlines
            ):
                break

            busy_ids = set(in_flight) | set(service_deadlines)
            available = [
                drone
                for drone in drones
                if not drone.is_frozen and drone.drone_id not in busy_ids
            ]
            planned_moves = []
            round_reserved = set(reserved_targets)
            safety_deferred_ids = set()
            if hasattr(planner, "begin_planning_round"):
                planner.begin_planning_round(reserved_targets)

            for drone in available:
                move = planner.get_next_move(drone)
                if move is None:
                    continue
                if any(
                        _targets_violate_separation(
                            move,
                            protected_target,
                            airsim_controller,
                        )
                        for protected_target in round_reserved
                ):
                    safety_deferrals += 1
                    safety_deferred_ids.add(drone.drone_id)
                    continue
                row, col = move
                if not grid.is_valid_cell(row, col):
                    continue
                waiting_announced.discard(drone.drone_id)
                safety_waiting_announced.discard(drone.drone_id)
                was_visited = grid.is_visited(row, col)
                if was_visited:
                    revisit_count += 1
                round_reserved.add(move)
                reserved_targets.add(move)
                planned_moves.append((drone, row, col, was_visited))

            planned_drone_ids = {
                drone.drone_id for drone, _, _, _ in planned_moves
            }
            for drone in available:
                if drone.drone_id in safety_deferred_ids:
                    # A separation deferral is temporary: the UAV still has
                    # assigned work, but an adjacent scan target is occupied.
                    # Do not label this as the end of its assignment.
                    waiting_announced.discard(drone.drone_id)
                    if drone.drone_id not in safety_waiting_announced:
                        safety_waiting_announced.add(drone.drone_id)
                        print(
                            f"Drone{drone.drone_id + 1} SAFETY HOLD: "
                            "waiting for scan-target clearance."
                        )
                        if hasattr(
                                airsim_controller,
                                "show_safety_waiting",
                        ):
                            airsim_controller.show_safety_waiting(drone)
                    continue
                if (
                        drone.drone_id not in planned_drone_ids
                        and drone.drone_id not in waiting_announced
                        and not grid.is_completed()
                ):
                    waiting_announced.add(drone.drone_id)
                    print(
                        f"Drone{drone.drone_id + 1} has no available "
                        "assigned work and is waiting."
                    )
                    if hasattr(airsim_controller, "show_workload_waiting"):
                        airsim_controller.show_workload_waiting(drone)

            if hasattr(planner, "pop_workload_transfer_events"):
                for event in planner.pop_workload_transfer_events():
                    event = {
                        "simulated_time": service_time[
                            event["helper_drone_id"]
                        ],
                        **event,
                    }
                    transfer_events.append(event)
                    print(
                        "WORKLOAD TRANSFER: "
                        f"Drone{event['helper_drone_id'] + 1} finished early "
                        f"and is helping Drone{event['donor_drone_id'] + 1} "
                        f"on row {event['lane'] + 1}"
                        + (
                            f" from station {event['entry_station']} at the "
                            "opposite end"
                            if event.get("entry_station") is not None
                            else ""
                        )
                        + " "
                        f"({event['cell_count']} remaining crops, "
                        f"{event['estimated_service_seconds']:.1f} s "
                        "estimated service)."
                    )
                    if hasattr(
                            airsim_controller,
                            "show_workload_transfer",
                    ):
                        airsim_controller.show_workload_transfer(event)

            transfer_moves = [
                (drone, row, col)
                for drone, row, col, _ in planned_moves
                if row != drone.x
                and getattr(
                    airsim_controller,
                    "row_transfer_altitude",
                    None,
                ) is not None
            ]
            row_transfer_barrier = (
                threading.Barrier(len(transfer_moves))
                if len(transfer_moves) > 1
                else None
            )

            for drone, row, col, was_visited in planned_moves:
                dispatch_count += 1
                if dispatch_count > max_dispatches:
                    raise RuntimeError(
                        "Workload mission exceeded the safe dispatch limit."
                    )
                future = executors[drone.drone_id].submit(
                    _execute_independent_air_cycle,
                    workers[drone.drone_id],
                    drone,
                    row,
                    col,
                    grid.get_task(row, col),
                    was_visited,
                    (
                        row_transfer_barrier
                        if any(
                            transfer_drone.drone_id == drone.drone_id
                            for transfer_drone, _, _ in transfer_moves
                        )
                        else None
                    ),
                )
                in_flight[drone.drone_id] = {
                    "future": future,
                    "drone": drone,
                    "row": row,
                    "col": col,
                    "was_visited": was_visited,
                }

            if (
                    not planned_moves
                    and not in_flight
                    and not service_deadlines
                    and not grid.is_completed()
            ):
                print(
                    "No safe transferable work remains; stopping the "
                    "independent workload mission."
                )
                break

            # Poll movement futures without blocking another drone's service
            # deadline.  The short interval also keeps the live camera window
            # responsive as completed frames arrive.
            sleep_seconds = 0.05
            if service_deadlines:
                sleep_seconds = min(
                    sleep_seconds,
                    max(
                        0.001,
                        min(service_deadlines.values()) - time.monotonic(),
                    ),
                )
            time.sleep(max(0.001, sleep_seconds))
    finally:
        for executor in executors.values():
            executor.shutdown(wait=True, cancel_futures=True)
        if workers:
            airsim_controller.merge_parallel_worker_metrics(
                workers.values()
            )
        if vehicles_enabled:
            airsim_controller.close(drones)

    makespan = max(last_action_finish.values(), default=0.0)
    idle_after_finish = {
        drone_id: max(0.0, makespan - finish_time)
        for drone_id, finish_time in last_action_finish.items()
    }
    metrics = airsim_controller.get_airsim_metrics()
    total_distance = sum(drone.total_distance for drone in drones)
    total_energy = sum(drone.energy for drone in drones)
    coverage = grid.coverage_percentage()
    total_idle_time = sum(idle_after_finish.values())
    task_counts = {
        action: sum(counts[action] for counts in action_counts.values())
        for action in WORKLOAD_ROW_ACTIONS
    }
    event_path = airsim_controller.project_root / "logs" / (
        f"workload_service_events_{airsim_controller.mission_id}.csv"
    )
    _write_service_events(service_events, event_path)

    return {
        "mission_id": airsim_controller.mission_id,
        "planner": planner.__class__.__name__,
        "mode": "AirSim",
        "completion_time": time.time() - start_wall_time,
        "simulated_time": makespan,
        "coverage": coverage,
        "simulated_service_makespan": makespan,
        "operation_time": time.time() - start_wall_time,
        "path_length": total_distance,
        "physical_distance_m": metrics.get("physical_distance_m", 0.0),
        "energy": total_energy,
        "collisions": collisions,
        "safety_separation_deferrals": safety_deferrals,
        "airsim_collisions": metrics.get("airsim_collisions", 0),
        "revisit_count": revisit_count,
        "images_captured": metrics.get("images_captured", 0),
        "camera_controlled_actions": metrics.get(
            "camera_controlled_actions",
            0,
        ),
        "camera_action_mismatches": metrics.get(
            "camera_action_mismatches",
            0,
        ),
        "mean_crop_texture_percent": metrics.get(
            "mean_crop_texture_percent",
            0.0,
        ),
        "perceived_sparse_cells": metrics.get("perceived_sparse_cells", 0),
        "perceived_moderate_cells": metrics.get(
            "perceived_moderate_cells",
            0,
        ),
        "perceived_dense_cells": metrics.get("perceived_dense_cells", 0),
        "landing_completed": metrics.get("landing_completed"),
        "idle_time": total_idle_time,
        "efficiency": coverage / total_distance if total_distance > 0 else 0.0,
        "inspection_tasks": task_counts["inspection"],
        "watering_tasks": task_counts["watering"],
        "planting_tasks": task_counts["planting"],
        "workload_transfer_count": len(transfer_events),
        "helper_cells_completed": sum(helper_cells.values()),
        "service_time_seconds": {
            f"Drone{drone_id + 1}": value
            for drone_id, value in service_time.items()
        },
        "idle_after_finish_seconds": {
            f"Drone{drone_id + 1}": value
            for drone_id, value in idle_after_finish.items()
        },
        "helper_cells_by_drone": {
            f"Drone{drone_id + 1}": value
            for drone_id, value in helper_cells.items()
        },
        "service_event_log": str(event_path),
        "transfer_events": transfer_events,
        "inspection_duration_seconds": durations["inspection"],
        "watering_duration_seconds": durations["watering"],
        "planting_duration_seconds": durations["planting"],
        "failure_injected": False,
        "failed_drone": None,
        "failure_cell": None,
        "failure_lane": None,
        "recovery_time": None,
        "recovery_simulated_time": None,
        "recovery_helper_drone": None,
        "recovery_cell": None,
    }


def run_workload_simulation(
        grid,
        drones,
        planner,
        airsim_controller=None,
        use_airsim=False,
        action_durations=None,
        realtime_scale=1.0,
):
    """Run independent UAV service clocks with safe lane-level transfers."""
    durations = dict(action_durations or ACTION_SERVICE_DURATIONS)
    missing = set(grid.ACTION_DURATIONS) - set(durations)
    if missing:
        raise ValueError(
            "Missing action durations for: " + ", ".join(sorted(missing))
        )
    if any(value < 0 for value in durations.values()):
        raise ValueError("Action durations cannot be negative.")
    if realtime_scale < 0:
        raise ValueError("realtime_scale cannot be negative.")

    airsim_active = use_airsim and airsim_controller is not None
    if airsim_active and hasattr(
            airsim_controller,
            "create_parallel_worker",
    ):
        return _run_parallel_airsim_workload(
            grid=grid,
            drones=drones,
            planner=planner,
            airsim_controller=airsim_controller,
            durations=durations,
            realtime_scale=realtime_scale,
        )

    ready_at = {drone.drone_id: 0.0 for drone in drones}
    wall_clock_start = time.monotonic()
    wall_ready_at = {
        drone.drone_id: wall_clock_start for drone in drones
    }
    service_time = {drone.drone_id: 0.0 for drone in drones}
    last_action_finish = {drone.drone_id: 0.0 for drone in drones}
    action_counts = {
        drone.drone_id: {
            "inspection": 0,
            "watering": 0,
            "planting": 0,
        }
        for drone in drones
    }
    helper_cells = {drone.drone_id: 0 for drone in drones}
    service_events = []
    transfer_events = []
    waiting_announced = set()
    current_time = 0.0
    collisions = 0
    revisit_count = 0
    iteration = 0
    max_iterations = max(100, grid.rows * grid.cols * 20)
    vehicles_enabled = False
    start_wall_time = time.time()

    try:
        if airsim_active:
            airsim_controller.connect()
            if hasattr(airsim_controller, "prepare_presentation"):
                airsim_controller.prepare_presentation(grid, drones)
            airsim_controller.enable_drones(drones)
            vehicles_enabled = True

        while iteration < max_iterations:
            iteration += 1
            if grid.is_completed():
                if airsim_active:
                    remaining_service = max(
                        0.0,
                        max(wall_ready_at.values(), default=time.monotonic())
                        - time.monotonic(),
                    )
                    if remaining_service > 0:
                        time.sleep(remaining_service)
                    break
                if all(
                    ready_at[drone.drone_id] <= current_time + 1e-9
                    for drone in drones
                ):
                    break

            if airsim_active:
                wall_now = time.monotonic()
                available = [
                    drone
                    for drone in drones
                    if not drone.is_frozen
                    and wall_ready_at[drone.drone_id] <= wall_now + 1e-9
                ]
            else:
                available = [
                    drone
                    for drone in drones
                    if not drone.is_frozen
                    and ready_at[drone.drone_id] <= current_time + 1e-9
                ]
            planned_moves = []
            reserved_positions = set()
            if hasattr(planner, "begin_planning_round"):
                planner.begin_planning_round()
            for drone in available:
                move = planner.get_next_move(drone)
                if move is None:
                    continue
                waiting_announced.discard(drone.drone_id)
                if move in reserved_positions:
                    collisions += 1
                    continue
                row, col = move
                if not grid.is_valid_cell(row, col):
                    continue
                was_visited = grid.is_visited(row, col)
                if was_visited:
                    revisit_count += 1
                reserved_positions.add(move)
                planned_moves.append((drone, row, col, was_visited))

            planned_drone_ids = {
                drone.drone_id for drone, _, _, _ in planned_moves
            }
            for drone in available:
                if (
                        drone.drone_id not in planned_drone_ids
                        and drone.drone_id not in waiting_announced
                        and not grid.is_completed()
                ):
                    waiting_announced.add(drone.drone_id)
                    print(
                        f"Drone{drone.drone_id + 1} has no available "
                        "assigned work and is waiting."
                    )
                    if airsim_active and hasattr(
                        airsim_controller,
                        "show_workload_waiting",
                    ):
                        airsim_controller.show_workload_waiting(drone)

            if hasattr(planner, "pop_workload_transfer_events"):
                for event in planner.pop_workload_transfer_events():
                    transfer_time = (
                        service_time[event["helper_drone_id"]]
                        if airsim_active
                        else current_time
                    )
                    event = {"simulated_time": transfer_time, **event}
                    transfer_events.append(event)
                    print(
                        "WORKLOAD TRANSFER: "
                        f"Drone{event['helper_drone_id'] + 1} finished early "
                        f"and is helping Drone{event['donor_drone_id'] + 1} "
                        f"on row {event['lane'] + 1}"
                        + (
                            f" from station {event['entry_station']} "
                            "at the opposite end"
                            if event.get("entry_station") is not None
                            else ""
                        )
                        + " "
                        f"({event['cell_count']} remaining crops, "
                        f"{event['estimated_service_seconds']:.1f} s "
                        "estimated service)."
                    )
                    if airsim_active and hasattr(
                        airsim_controller,
                        "show_workload_transfer",
                    ):
                        airsim_controller.show_workload_transfer(event)

            if planned_moves:
                if airsim_active:
                    airsim_controller.move_drones_to_cells([
                        (drone, row, col)
                        for drone, row, col, _ in planned_moves
                    ])

                camera_decisions = {}
                unvisited_moves = [
                    # Pass the controlled-layout task as independent expected
                    # ground truth for the mismatch metric.  The camera's
                    # recommendation below still selects the actual action.
                    (drone, row, col, grid.get_task(row, col))
                    for drone, row, col, was_visited in planned_moves
                    if not was_visited
                ]
                if airsim_active and unvisited_moves:
                    decisions = (
                        airsim_controller.capture_crop_images(unvisited_moves)
                        or []
                    )
                    for decision in decisions:
                        action = (
                            decision.get("analysis", {}).get(
                                "recommended_task"
                            )
                            or decision.get("recommended_task")
                            or decision.get("action")
                            or decision.get("task_type")
                        )
                        camera_decisions[
                            (
                                decision["drone_id"],
                                decision["row"],
                                decision["column"],
                            )
                        ] = (action, decision.get("analysis", decision))

                completed_moves = []
                for drone, row, col, was_visited in planned_moves:
                    if was_visited:
                        drone.move_to(row, col)
                        if airsim_active:
                            wall_ready_at[drone.drone_id] = time.monotonic()
                        else:
                            ready_at[drone.drone_id] = current_time
                        continue

                    camera_decision = camera_decisions.get(
                        (drone.drone_id, row, col)
                    )
                    if camera_decision is None:
                        action, _, observation = grid.perform_required_action(
                            row,
                            col,
                        )
                    else:
                        action, perception = camera_decision
                        action, _, observation = grid.perform_perceived_action(
                            row,
                            col,
                            action,
                            perception=perception,
                        )

                    duration = float(durations[action])
                    drone.move_to(
                        row,
                        col,
                        task_type=action,
                        action_duration=duration,
                    )
                    simulated_start = (
                        service_time[drone.drone_id]
                        if airsim_active
                        else current_time
                    )
                    finish_time = simulated_start + duration
                    ready_at[drone.drone_id] = finish_time
                    if airsim_active:
                        wall_ready_at[drone.drone_id] = (
                            time.monotonic() + duration * realtime_scale
                        )
                    last_action_finish[drone.drone_id] = finish_time
                    service_time[drone.drone_id] += duration
                    action_counts[drone.drone_id][action] += 1
                    if drone.helper_mode:
                        helper_cells[drone.drone_id] += 1
                    completed_moves.append((drone, row, col, action))
                    service_events.append({
                        "simulated_start_seconds": simulated_start,
                        "simulated_finish_seconds": finish_time,
                        "drone": f"Drone{drone.drone_id + 1}",
                        "row": row + 1,
                        "station": col + 1,
                        "action": action,
                        "service_duration_seconds": duration,
                        "helper_mode": drone.helper_mode,
                        "nominal_owner": (
                            f"Drone{row % len(drones) + 1}"
                            if planner.sweep_axis == "row"
                            else ""
                        ),
                        "observation_source": observation.get(
                            "observation_source",
                            "grid_state",
                        ),
                    })
                    print(
                        f"Drone{drone.drone_id + 1} begins {action} at "
                        f"R{row + 1} S{col + 1} for {duration:.1f} s"
                        + (" [HELPER]" if drone.helper_mode else "")
                    )

                if airsim_active and completed_moves and hasattr(
                    airsim_controller,
                    "show_cell_actions",
                ):
                    airsim_controller.show_cell_actions(
                        completed_moves,
                        action_durations=durations,
                    )
            else:
                if airsim_active:
                    wall_now = time.monotonic()
                    future_wall_times = [
                        wall_ready_at[drone.drone_id]
                        for drone in drones
                        if not drone.is_frozen
                        and wall_ready_at[drone.drone_id] > wall_now + 1e-9
                    ]
                    if future_wall_times:
                        time.sleep(
                            max(0.0, min(future_wall_times) - wall_now)
                        )
                        continue
                    if not grid.is_completed():
                        print(
                            "No safe transferable work remains; stopping the "
                            "independent workload mission."
                        )
                    break

                future_times = [
                    ready_at[drone.drone_id]
                    for drone in drones
                    if ready_at[drone.drone_id] > current_time + 1e-9
                ]
                if not future_times:
                    if not grid.is_completed():
                        print(
                            "No safe transferable work remains; stopping the "
                            "independent workload mission."
                        )
                    break

            # AirSim actions use real wall-clock deadlines. Time spent moving,
            # fine-centering, capturing, or classifying another UAV therefore
            # counts concurrently toward every active service timer.
            if airsim_active:
                continue

            future_times = [
                ready_at[drone.drone_id]
                for drone in drones
                if ready_at[drone.drone_id] > current_time + 1e-9
            ]
            if future_times:
                next_time = min(future_times)
                delay = max(0.0, next_time - current_time)
                current_time = next_time

        if iteration >= max_iterations:
            raise RuntimeError(
                "Workload mission exceeded the safe iteration limit."
            )
    finally:
        if airsim_active and vehicles_enabled:
            airsim_controller.close(drones)

    makespan = max(last_action_finish.values(), default=0.0)
    idle_after_finish = {
        drone_id: max(0.0, makespan - finish_time)
        for drone_id, finish_time in last_action_finish.items()
    }
    metrics = (
        airsim_controller.get_airsim_metrics()
        if airsim_active
        else _default_airsim_metrics()
    )
    task_counts = {
        action: sum(counts[action] for counts in action_counts.values())
        for action in WORKLOAD_ROW_ACTIONS
    }
    mission_id = (
        airsim_controller.mission_id if airsim_active else "grid_test"
    )
    project_root = (
        airsim_controller.project_root
        if airsim_active
        else Path(__file__).resolve().parents[1]
    )
    event_path = project_root / "logs" / (
        f"workload_service_events_{mission_id}.csv"
    )
    if airsim_active:
        _write_service_events(service_events, event_path)

    total_distance = sum(drone.total_distance for drone in drones)
    total_energy = sum(drone.energy for drone in drones)
    coverage = grid.coverage_percentage()
    total_idle_time = sum(idle_after_finish.values())

    return {
        "mission_id": mission_id,
        "planner": planner.__class__.__name__,
        "mode": "AirSim" if airsim_active else "Grid",
        "completion_time": time.time() - start_wall_time,
        "simulated_time": makespan,
        "coverage": coverage,
        "simulated_service_makespan": makespan,
        "operation_time": time.time() - start_wall_time,
        "path_length": total_distance,
        "physical_distance_m": metrics.get("physical_distance_m", 0.0),
        "energy": total_energy,
        "collisions": collisions,
        "airsim_collisions": metrics.get("airsim_collisions", 0),
        "revisit_count": revisit_count,
        "images_captured": metrics.get("images_captured", 0),
        "camera_controlled_actions": metrics.get(
            "camera_controlled_actions",
            0,
        ),
        "camera_action_mismatches": metrics.get(
            "camera_action_mismatches",
            0,
        ),
        "mean_crop_texture_percent": metrics.get(
            "mean_crop_texture_percent",
            0.0,
        ),
        "perceived_sparse_cells": metrics.get("perceived_sparse_cells", 0),
        "perceived_moderate_cells": metrics.get(
            "perceived_moderate_cells",
            0,
        ),
        "perceived_dense_cells": metrics.get("perceived_dense_cells", 0),
        "landing_completed": metrics.get("landing_completed"),
        "idle_time": total_idle_time,
        "efficiency": coverage / total_distance if total_distance > 0 else 0.0,
        "inspection_tasks": task_counts["inspection"],
        "watering_tasks": task_counts["watering"],
        "planting_tasks": task_counts["planting"],
        "workload_transfer_count": len(transfer_events),
        "helper_cells_completed": sum(helper_cells.values()),
        "service_time_seconds": {
            f"Drone{drone_id + 1}": value
            for drone_id, value in service_time.items()
        },
        "idle_after_finish_seconds": {
            f"Drone{drone_id + 1}": value
            for drone_id, value in idle_after_finish.items()
        },
        "helper_cells_by_drone": {
            f"Drone{drone_id + 1}": value
            for drone_id, value in helper_cells.items()
        },
        "service_event_log": str(event_path) if airsim_active else "",
        "transfer_events": transfer_events,
        "inspection_duration_seconds": durations["inspection"],
        "watering_duration_seconds": durations["watering"],
        "planting_duration_seconds": durations["planting"],
        "failure_injected": False,
        "failed_drone": None,
        "failure_cell": None,
        "failure_lane": None,
        "recovery_time": None,
        "recovery_simulated_time": None,
        "recovery_helper_drone": None,
        "recovery_cell": None,
    }
