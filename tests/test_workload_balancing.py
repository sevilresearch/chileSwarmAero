import contextlib
import io
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from Environment.drone import Drone
from Environment.grid import Grid
from Experiments.workload_balancing import (
    ACTION_SERVICE_DURATIONS,
    FULL_FIELD_ACTION_DURATIONS,
    configure_workload_demo_grid,
    run_workload_simulation,
)
from Experiments.run_experiments import run_simulation
from Planners.pcp_planner import PCPPlanner
from Planners.workload_balancing_lp_planner import (
    WorkloadBalancingLPPlanner,
)


class WorkloadBalancingTests(unittest.TestCase):
    def _environment(self):
        grid = Grid(6, 4, task_mode="uniform", seed=7)
        configure_workload_demo_grid(grid, active_rows=6)
        drones = [Drone(index, index, 0) for index in range(3)]
        return grid, drones

    def _run_quietly(self, grid, drones, planner):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_workload_simulation(
                grid,
                drones,
                planner,
                action_durations=ACTION_SERVICE_DURATIONS,
            )

    def test_controlled_layout_repeats_unequal_action_rows(self):
        grid = Grid(9, 4, task_mode="uniform", seed=7)

        counts = configure_workload_demo_grid(
            grid,
            active_rows=6,
            mark_inactive_rows=True,
        )

        self.assertEqual(
            [grid.tasks[row][0] for row in range(6)],
            [
                "inspection",
                "watering",
                "planting",
                "inspection",
                "watering",
                "planting",
            ],
        )
        self.assertEqual(
            counts,
            {"inspection": 8, "watering": 8, "planting": 8},
        )
        self.assertTrue(
            all(
                grid.is_obstacle(row, col)
                for row in range(6, 9)
                for col in range(4)
            )
        )

    def test_pcp_preserves_fixed_work_and_early_uavs_wait(self):
        grid, drones = self._environment()
        planner = PCPPlanner(grid, drones, sweep_axis="row")

        results = self._run_quietly(grid, drones, planner)

        self.assertEqual(results["coverage"], 100.0)
        self.assertEqual(results["simulated_service_makespan"], 400.0)
        self.assertEqual(
            results["service_time_seconds"],
            {"Drone1": 80.0, "Drone2": 240.0, "Drone3": 400.0},
        )
        self.assertEqual(
            results["idle_after_finish_seconds"],
            {"Drone1": 320.0, "Drone2": 160.0, "Drone3": 0.0},
        )
        self.assertEqual(results["workload_transfer_count"], 0)
        self.assertEqual(results["helper_cells_completed"], 0)

    def test_lp_finishes_own_row_then_helps_from_opposite_end(self):
        grid, drones = self._environment()
        planner = WorkloadBalancingLPPlanner(
            grid,
            drones,
            sweep_axis="row",
            action_durations=ACTION_SERVICE_DURATIONS,
        )

        results = self._run_quietly(grid, drones, planner)

        self.assertEqual(results["coverage"], 100.0)
        self.assertEqual(results["simulated_service_makespan"], 250.0)
        self.assertLess(results["simulated_service_makespan"], 400.0)
        self.assertEqual(results["workload_transfer_count"], 5)
        self.assertEqual(results["helper_cells_completed"], 6)
        transfer = results["transfer_events"][0]
        self.assertEqual(transfer["helper_drone_id"], 0)
        self.assertEqual(transfer["donor_drone_id"], 1)
        self.assertEqual(transfer["lane"], 1)
        self.assertEqual(transfer["entry_station"], 4)
        self.assertTrue(transfer["shared_active_lane"])
        self.assertTrue(
            all(row == 0 for row, _, _ in drones[0].visited_cells[:4])
        )
        self.assertEqual(
            drones[0].visited_cells[4],
            (1, 3, "watering"),
        )
        self.assertEqual(results["collisions"], 0)
        self.assertEqual(results["revisit_count"], 0)

    def test_full_field_uses_independent_workload_and_lp_helping(self):
        def run_full_field(planner_type):
            grid = Grid(15, 12, task_mode="mixed", seed=20260913)
            drones = [Drone(index, index, 0) for index in range(3)]
            if planner_type == "lp":
                planner = WorkloadBalancingLPPlanner(
                    grid,
                    drones,
                    sweep_axis="row",
                    action_durations=FULL_FIELD_ACTION_DURATIONS,
                )
            else:
                planner = PCPPlanner(grid, drones, sweep_axis="row")
            with contextlib.redirect_stdout(io.StringIO()):
                return run_simulation(
                    grid,
                    drones,
                    planner,
                    independent_execution=True,
                    action_durations=FULL_FIELD_ACTION_DURATIONS,
                )

        pcp = run_full_field("pcp")
        lp = run_full_field("lp")

        self.assertEqual(pcp["coverage"], 100.0)
        self.assertEqual(lp["coverage"], 100.0)
        self.assertEqual(pcp["workload_transfer_count"], 0)
        self.assertEqual(pcp["helper_cells_completed"], 0)
        self.assertGreater(lp["workload_transfer_count"], 0)
        self.assertGreater(lp["helper_cells_completed"], 0)
        self.assertLess(
            lp["simulated_service_makespan"],
            pcp["simulated_service_makespan"],
        )
        self.assertEqual(lp["collisions"], 0)
        self.assertEqual(lp["revisit_count"], 0)
        self.assertEqual(
            lp["inspection_duration_seconds"],
            FULL_FIELD_ACTION_DURATIONS["inspection"],
        )

    def test_airsim_contract_uses_camera_actions_and_duration_markers(self):
        class FakeAirSimController:
            def __init__(self, project_root):
                self.project_root = Path(project_root)
                self.mission_id = "workload_contract_test"
                self.scans = []
                self.marker_durations = []
                self.transfers = []
                self.closed = False

            def connect(self):
                return True

            def enable_drones(self, drones):
                pass

            def move_drones_to_cells(self, moves):
                pass

            def capture_crop_images(self, moves):
                decisions = []
                for drone, row, col, expected_task in moves:
                    self.scans.append((drone.drone_id, row, col))
                    decisions.append({
                        "drone_id": drone.drone_id,
                        "row": row,
                        "column": col,
                        "action": expected_task,
                        "analysis": {
                            "recommended_task": expected_task,
                            "detected_crop_color": "controlled",
                            "detected_crop_state": "controlled",
                            "visual_confidence_percent": 100.0,
                        },
                    })
                return decisions

            def show_cell_actions(
                    self,
                    completed_moves,
                    action_durations=None,
            ):
                self.marker_durations.append(dict(action_durations))

            def show_workload_transfer(self, event):
                self.transfers.append(event)

            def close(self, drones):
                self.closed = True

            def get_airsim_metrics(self):
                return {
                    "physical_distance_m": 0.0,
                    "airsim_collisions": 0,
                    "images_captured": len(self.scans),
                    "camera_controlled_actions": len(self.scans),
                    "camera_action_mismatches": 0,
                    "landing_completed": self.closed,
                }

        grid = Grid(6, 2, task_mode="uniform", seed=7)
        configure_workload_demo_grid(grid, active_rows=6)
        drones = [Drone(index, index, 0) for index in range(3)]
        planner = WorkloadBalancingLPPlanner(
            grid,
            drones,
            sweep_axis="row",
            action_durations=ACTION_SERVICE_DURATIONS,
        )

        with TemporaryDirectory() as directory:
            controller = FakeAirSimController(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                results = run_workload_simulation(
                    grid,
                    drones,
                    planner,
                    airsim_controller=controller,
                    use_airsim=True,
                    action_durations=ACTION_SERVICE_DURATIONS,
                    realtime_scale=0.001,
                )

        self.assertEqual(results["coverage"], 100.0)
        self.assertEqual(len(controller.scans), 12)
        self.assertEqual(len(set(controller.scans)), 12)
        self.assertTrue(controller.closed)
        self.assertTrue(controller.transfers)
        first_transfer = controller.transfers[0]
        self.assertEqual(first_transfer["helper_drone_id"], 0)
        self.assertEqual(first_transfer["donor_drone_id"], 1)
        self.assertEqual(first_transfer["lane"], 1)
        self.assertEqual(first_transfer["entry_station"], 2)
        self.assertTrue(first_transfer["shared_active_lane"])
        self.assertTrue(controller.marker_durations)
        self.assertTrue(
            all(
                marker == ACTION_SERVICE_DURATIONS
                for marker in controller.marker_durations
            )
        )

    def test_parallel_airsim_dispatch_does_not_wait_for_slower_uavs(self):
        class FakeWorker:
            def __init__(self, shared, drone_id):
                self.shared = shared
                self.drone_id = drone_id
                self.scan_count = 0

            def move_drones_to_cells(self, moves):
                drone, row, col = moves[0]
                with self.shared["lock"]:
                    self.shared["starts"][(drone.drone_id, row, col)] = (
                        time.monotonic()
                    )
                time.sleep(0.005)

            def capture_crop_images(self, moves):
                drone, row, col, expected_task = moves[0]
                self.scan_count += 1
                return [{
                    "drone_id": drone.drone_id,
                    "row": row,
                    "column": col,
                    "action": expected_task,
                    "analysis": {
                        "recommended_task": expected_task,
                        "detected_crop_color": "controlled",
                        "detected_crop_state": "controlled",
                        "visual_confidence_percent": 100.0,
                    },
                }]

        class ParallelFakeAirSimController:
            def __init__(self, project_root):
                self.project_root = Path(project_root)
                self.mission_id = "parallel_workload_contract_test"
                self.row_spacing = 2.0
                self.column_spacing = 5.0
                self.minimum_uav_separation_m = 2.5
                self.shared = {
                    "lock": threading.Lock(),
                    "starts": {},
                }
                self.scan_count = 0
                self.closed = False

            def connect(self):
                return True

            def enable_drones(self, drones):
                pass

            def create_parallel_worker(self, drone):
                return FakeWorker(self.shared, drone.drone_id)

            def merge_parallel_worker_metrics(self, workers):
                self.scan_count = sum(worker.scan_count for worker in workers)

            def show_cell_actions(self, moves, action_durations=None):
                pass

            def show_workload_waiting(self, drone):
                pass

            def close(self, drones):
                self.closed = True

            def get_airsim_metrics(self):
                return {
                    "physical_distance_m": 0.0,
                    "airsim_collisions": 0,
                    "images_captured": self.scan_count,
                    "camera_controlled_actions": self.scan_count,
                    "camera_action_mismatches": 0,
                    "landing_completed": self.closed,
                }

        grid = Grid(3, 2, task_mode="uniform", seed=7)
        configure_workload_demo_grid(grid, active_rows=3)
        drones = [Drone(index, index, 0) for index in range(3)]
        planner = PCPPlanner(grid, drones, sweep_axis="row")
        durations = {
            "inspection": 0.03,
            "watering": 0.09,
            "planting": 0.15,
        }

        with TemporaryDirectory() as directory:
            controller = ParallelFakeAirSimController(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                results = run_workload_simulation(
                    grid,
                    drones,
                    planner,
                    airsim_controller=controller,
                    use_airsim=True,
                    action_durations=durations,
                    realtime_scale=1.0,
                )

        starts = controller.shared["starts"]
        self.assertEqual(results["coverage"], 100.0)
        self.assertEqual(results["images_captured"], 6)
        self.assertTrue(controller.closed)
        self.assertGreater(results["safety_separation_deferrals"], 0)
        self.assertLess(starts[(0, 0, 1)], starts[(1, 1, 1)])
        self.assertLess(starts[(0, 0, 1)], starts[(2, 2, 1)])
        self.assertGreater(
            starts[(1, 1, 0)] - starts[(2, 2, 0)],
            durations["planting"] * 0.8,
        )


if __name__ == "__main__":
    unittest.main()
