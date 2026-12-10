import contextlib
import csv
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from AirSimBridge.airsim_controller import AirSimController
from Experiments.crop_layout import build_crop_layout, export_crop_layout
from Experiments.deployment_experiments import deployment_positions
from Experiments.failure_timing_analysis import (
    calculate_statistics as calculate_failure_timing_statistics,
    pair_rows as pair_failure_timing_rows,
)
from Experiments.failure_timing_experiments import (
    failure_threshold,
    run_suite as run_failure_timing_suite,
)
from Experiments.final_airsim_experiment_status import (
    EXPERIMENT_TARGETS,
    record_matches_target,
)
from Environment.drone import Drone
from Environment.grid import Grid
from Experiments.run_experiments import run_simulation
from Experiments.perception_evaluation import evaluate_perception
from Planners.lp_planner import LPPlanner
from Planners.pcp_planner import PCPPlanner
from Perception.crop_analyzer import CropAnalyzer
from Perception.camera_preview import render_camera_preview
from airsim_midmission_failure_validation import (
    failure_threshold_for_timing,
)


class AgriculturalStateTests(unittest.TestCase):
    def test_state_is_hidden_until_arrival_and_action_updates_it(self):
        grid = Grid(1, 1, task_mode="all_watering", seed=1)
        self.assertIsNone(grid.get_observation(0, 0))

        action, duration, observation = grid.perform_required_action(0, 0)

        self.assertEqual(action, "watering")
        self.assertEqual(duration, 0.4)
        self.assertEqual(observation["crop_status"], 1)
        self.assertEqual(observation["moisture_level"], 0)
        self.assertEqual(grid.moisture_level[0][0], 1)
        self.assertTrue(grid.is_visited(0, 0))

    def test_camera_action_synchronizes_visual_and_logical_crop_state(self):
        grid = Grid(1, 1, task_mode="all_watering", seed=1)

        action, duration, observation = grid.perform_perceived_action(
            0,
            0,
            "planting",
            perception={
                "detected_crop_color": "green",
                "detected_crop_state": "seedling",
                "visual_confidence_percent": 81.5,
            },
        )

        self.assertEqual(action, "planting")
        self.assertEqual(duration, 1.0)
        self.assertEqual(observation["observation_source"], "downward_camera")
        self.assertEqual(observation["crop_status"], 0)
        self.assertEqual(observation["moisture_level"], 0)
        self.assertEqual(observation["detected_crop_color"], "green")
        self.assertEqual(grid.completed_actions[(0, 0)], "planting")
        self.assertEqual(grid.tasks[0][0], "planting")
        self.assertTrue(grid.is_visited(0, 0))

    def test_lane_boundary_path_crosses_only_at_an_end(self):
        grid = Grid(3, 4, task_mode="uniform")
        path = grid.shortest_path((1, 1), (2, 2), sweep_axis="row")

        crossings = [
            source
            for source, target in zip(path, path[1:])
            if source[0] != target[0]
        ]
        self.assertTrue(crossings)
        self.assertTrue(all(col in (0, 3) for _, col in crossings))

    def test_generated_obstacles_preserve_reachability(self):
        grid = Grid(
            7,
            15,
            task_mode="mixed",
            obstacle_rate=0.20,
            seed=11,
        )
        start = grid.unvisited_cells()[0]
        for target in grid.unvisited_cells():
            self.assertTrue(grid.shortest_path(start, target))

    def test_clustered_tasks_are_reproducible_and_spatial(self):
        first = Grid(15, 30, task_mode="clustered", seed=91)
        second = Grid(15, 30, task_mode="clustered", seed=91)
        mixed = Grid(15, 30, task_mode="mixed", seed=91)

        self.assertEqual(first.tasks, second.tasks)
        self.assertNotEqual(first.tasks, mixed.tasks)
        self.assertEqual(
            {task for row in first.tasks for task in row},
            {"inspection", "watering", "planting"},
        )

        clustered_matches = sum(
            first.tasks[row][col] == first.tasks[row][col + 1]
            for row in range(first.rows)
            for col in range(first.cols - 1)
        )
        mixed_matches = sum(
            mixed.tasks[row][col] == mixed.tasks[row][col + 1]
            for row in range(mixed.rows)
            for col in range(mixed.cols - 1)
        )
        self.assertGreater(clustered_matches, mixed_matches)

    def test_unknown_task_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            Grid(3, 4, task_mode="not_a_task_mode")


class CropPerceptionTests(unittest.TestCase):
    def test_center_crop_color_drives_state_and_recommendation(self):
        from PIL import Image, ImageDraw

        analyzer = CropAnalyzer()
        cases = {
            "red": ((255, 45, 25), "mature", "dense", "inspection"),
            "yellow": ((245, 225, 45), "stressed", "moderate", "watering"),
            "green": ((70, 245, 45), "seedling", "sparse", "planting"),
        }
        for color, (
            crop_rgb,
            expected_state,
            expected_density,
            expected_task,
        ) in cases.items():
            with self.subTest(color=color):
                image = Image.new("RGB", (200, 160), (190, 130, 95))
                draw = ImageDraw.Draw(image)
                draw.ellipse((75, 55, 125, 105), fill=crop_rgb)
                encoded = io.BytesIO()
                image.save(encoded, format="PNG")

                result = analyzer.analyze_bytes(encoded.getvalue())

                self.assertEqual(result["detected_crop_color"], color)
                self.assertEqual(
                    result["detected_crop_state"],
                    expected_state,
                )
                self.assertEqual(
                    result["relative_density_class"],
                    expected_density,
                )
                self.assertEqual(
                    result["recommended_task"],
                    expected_task,
                )
                self.assertGreater(
                    result["visual_confidence_percent"],
                    50.0,
                )

    def test_evaluation_uses_independent_station_ground_truth(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            truth_path = root / "truth.csv"
            predictions_path = root / "predictions.csv"
            output_path = root / "evaluation"

            with truth_path.open("w", newline="") as output_file:
                writer = csv.DictWriter(
                    output_file,
                    fieldnames=("row", "column", "task_type"),
                )
                writer.writeheader()
                writer.writerows((
                    {"row": 0, "column": 0, "task_type": "inspection"},
                    {"row": 0, "column": 1, "task_type": "watering"},
                    {"row": 0, "column": 2, "task_type": "planting"},
                ))

            with predictions_path.open("w", newline="") as output_file:
                writer = csv.DictWriter(
                    output_file,
                    fieldnames=(
                        "row", "column", "recommended_task",
                        "detected_crop_color", "detected_crop_state",
                        "relative_density_class",
                        "visual_confidence_percent",
                    ),
                )
                writer.writeheader()
                writer.writerows((
                    {
                        "row": 0, "column": 0,
                        "recommended_task": "inspection",
                        "detected_crop_color": "red",
                        "detected_crop_state": "mature",
                        "relative_density_class": "dense",
                        "visual_confidence_percent": 80,
                    },
                    {
                        "row": 0, "column": 1,
                        "recommended_task": "inspection",
                        "detected_crop_color": "red",
                        "detected_crop_state": "mature",
                        "relative_density_class": "dense",
                        "visual_confidence_percent": 75,
                    },
                    {
                        "row": 0, "column": 2,
                        "recommended_task": "planting",
                        "detected_crop_color": "green",
                        "detected_crop_state": "seedling",
                        "relative_density_class": "sparse",
                        "visual_confidence_percent": 70,
                    },
                ))

            result = evaluate_perception(
                truth_path,
                predictions_path,
                output_path,
            )

            self.assertAlmostEqual(
                result["summary"]["task_accuracy"],
                2 / 3,
            )
            self.assertEqual(
                result["confusion_matrix"]["watering"]["inspection"],
                1,
            )
            self.assertTrue(
                (output_path / "perception_confusion_matrix.csv").exists()
            )

    def test_evaluation_can_select_failure_mission_grid_shape(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            truth_path = root / "truth.csv"
            predictions_path = root / "predictions.csv"

            with truth_path.open("w", newline="") as output_file:
                writer = csv.DictWriter(
                    output_file,
                    fieldnames=("row", "column", "task_type"),
                )
                writer.writeheader()
                writer.writerows((
                    {"row": 0, "column": 0, "task_type": "inspection"},
                    {"row": 0, "column": 1, "task_type": "watering"},
                    {"row": 1, "column": 0, "task_type": "planting"},
                    {"row": 1, "column": 1, "task_type": "inspection"},
                ))

            with predictions_path.open("w", newline="") as output_file:
                writer = csv.DictWriter(
                    output_file,
                    fieldnames=(
                        "row", "column", "recommended_task",
                        "detected_crop_color", "detected_crop_state",
                        "relative_density_class",
                        "visual_confidence_percent",
                    ),
                )
                writer.writeheader()
                writer.writerows((
                    {
                        "row": 0, "column": 0,
                        "recommended_task": "inspection",
                        "detected_crop_color": "red",
                        "detected_crop_state": "mature",
                        "relative_density_class": "dense",
                        "visual_confidence_percent": 80,
                    },
                    {
                        "row": 0, "column": 1,
                        "recommended_task": "watering",
                        "detected_crop_color": "yellow",
                        "detected_crop_state": "stressed",
                        "relative_density_class": "moderate",
                        "visual_confidence_percent": 81,
                    },
                ))

            result = evaluate_perception(
                truth_path,
                predictions_path,
                grid_shape=(1, 2),
            )

            self.assertEqual(result["summary"]["evaluated_cells"], 2)
            self.assertEqual(result["summary"]["task_accuracy"], 1.0)


class DeploymentStrategyTests(unittest.TestCase):
    def test_centralized_positions_are_adjacent_at_near_edge(self):
        positions = deployment_positions("centralized", 15, 30, 3, 10)
        self.assertEqual(positions, [(0, 0), (1, 0), (2, 0)])

    def test_distributed_positions_span_the_field_width(self):
        positions = deployment_positions("distributed", 15, 30, 3, 10)
        self.assertEqual(positions, [(0, 0), (7, 0), (14, 0)])

    def test_random_positions_are_unique_and_reproducible(self):
        first = deployment_positions("random", 15, 30, 3, 77)
        second = deployment_positions("random", 15, 30, 3, 77)

        self.assertEqual(first, second)
        self.assertEqual(len(set(first)), 3)
        self.assertTrue(
            all(0 <= row < 15 and 0 <= col < 30 for row, col in first)
        )


class FailureTimingExperimentTests(unittest.TestCase):
    def test_failure_threshold_uses_requested_progress_fraction(self):
        self.assertEqual(failure_threshold(100, 0.10), 10)
        self.assertEqual(failure_threshold(100, 0.50), 50)
        self.assertEqual(failure_threshold(100, 0.80), 80)
        self.assertEqual(failure_threshold(3, 0.80), 2)

        with self.assertRaises(ValueError):
            failure_threshold(100, 0)
        with self.assertRaises(ValueError):
            failure_threshold(1, 0.50)

    def test_airsim_failure_thresholds_match_timing_study(self):
        self.assertEqual(failure_threshold_for_timing("early"), 8)
        self.assertEqual(failure_threshold_for_timing("middle"), 36)
        self.assertEqual(failure_threshold_for_timing("late"), 58)

        with self.assertRaises(ValueError):
            failure_threshold_for_timing("unknown")

    def test_final_airsim_target_requires_final_configuration(self):
        target = {
            "planner": "LPPlanner",
            "scenario": "middle_single_uav_failure",
            "rows": 6,
            "columns": 12,
            "failure_after_completed_cells": "36",
        }
        record = {
            "validation_passed": "True",
            "planner": "LPPlanner",
            "scenario": "middle_single_uav_failure",
            "rows": "6",
            "columns": "12",
            "failure_after_completed_cells": "36",
            "velocity_mps": "2",
            "altitude_ned_m": "-3",
            "row_spacing_m": "2",
            "column_spacing_m": "5",
            "scan_start_y_m": "1.5",
        }

        self.assertTrue(record_matches_target(record, target))
        record["altitude_ned_m"] = "-5"
        self.assertFalse(record_matches_target(record, target))

    def test_final_airsim_plan_uses_single_integration_run_per_scenario(self):
        self.assertTrue(
            all(target["target_runs"] == 1 for target in EXPERIMENT_TARGETS)
        )

    def test_failure_timing_suite_matches_all_stages_and_uavs(self):
        with contextlib.redirect_stdout(io.StringIO()):
            records = run_failure_timing_suite(
                trials=1,
                task_modes=("uniform",),
                obstacle_rates=(0.0,),
            )

        self.assertEqual(len(records), 18)
        self.assertEqual(
            {
                (record["failure_timing"], record["configured_failed_drone"])
                for record in records
            },
            {
                (timing, drone)
                for timing in ("early", "middle", "late")
                for drone in (1, 2, 3)
            },
        )
        lp_records = [
            record for record in records
            if record["planner"] == "LPPlanner"
        ]
        self.assertTrue(all(record["failure_injected"] for record in records))
        self.assertTrue(all(record["coverage"] == 100.0 for record in lp_records))
        direct_takeover_records = [
            record for record in lp_records
            if record["failure_timing"] in ("early", "middle")
        ]
        self.assertTrue(
            all(record["recovery_detected"] for record in direct_takeover_records)
        )

    def test_failure_timing_analysis_preserves_matched_pairs(self):
        with contextlib.redirect_stdout(io.StringIO()):
            records = run_failure_timing_suite(
                trials=1,
                task_modes=("uniform",),
                obstacle_rates=(0.0,),
            )
        text_rows = [
            {key: str(value) for key, value in record.items()}
            for record in records
        ]

        pairs = pair_failure_timing_rows(text_rows)
        comparisons = calculate_failure_timing_statistics(text_rows)

        self.assertEqual(len(pairs), 9)
        self.assertTrue(all(len(group) == 1 for group in pairs.values()))
        self.assertEqual(len(comparisons), 18)
        self.assertEqual(
            {row["metric"] for row in comparisons},
            {"coverage", "completion_rate"},
        )


class CropLayoutTests(unittest.TestCase):
    class ControllerStub:
        row_spacing = 2
        column_spacing = 5
        scan_start_y = 1.5
        altitude = -5

        def grid_to_world(self, row, col):
            return (
                row * self.row_spacing,
                self.scan_start_y + col * self.column_spacing,
                self.altitude,
            )

    def test_proposal_layout_has_15_rows_and_180_crop_stations(self):
        grid = Grid(15, 12, task_mode="mixed", seed=20260913)
        records = build_crop_layout(grid, self.ControllerStub())

        self.assertEqual(len(records), 180)
        self.assertEqual(
            {record["row_label"] for record in records},
            set(range(1, 16)),
        )
        self.assertEqual(
            {record["station_label"] for record in records},
            set(range(1, 13)),
        )
        self.assertEqual(records[0]["world_x_m"], 0)
        self.assertEqual(records[0]["world_y_m"], 1.5)
        self.assertEqual(records[-1]["world_x_m"], 28)
        self.assertEqual(records[-1]["world_y_m"], 56.5)

    def test_layout_export_preserves_task_visual_semantics(self):
        grid = Grid(3, 3, task_mode="mixed", seed=8)
        with TemporaryDirectory() as directory:
            output_path = export_crop_layout(
                grid,
                self.ControllerStub(),
                Path(directory) / "layout.csv",
            )
            self.assertTrue(output_path.exists())

        records = build_crop_layout(grid, self.ControllerStub())
        for record in records:
            self.assertEqual(record["cluster_size"], 1)
            self.assertGreater(record["crop_scale"], 0)
            if record["task_type"] == "planting":
                self.assertEqual(record["crop_state"], "young_seedling")
                self.assertLess(record["crop_scale"], 1.0)

    def test_perception_records_have_a_separate_per_mission_table(self):
        controller = AirSimController()
        record = {
            "mission_id": "test_mission",
            "row": 0,
            "column": 0,
            "detected_crop_color": "red",
            "recommended_task": "inspection",
        }

        with TemporaryDirectory() as directory:
            root = Path(directory)
            controller.perception_log_path = root / "master.csv"
            controller.mission_perception_log_path = (
                root / "test_mission" / "perception_results.csv"
            )

            controller._append_perception_records([record])

            self.assertTrue(controller.perception_log_path.exists())
            self.assertTrue(controller.mission_perception_log_path.exists())
            self.assertEqual(
                controller.perception_log_path.read_text(),
                controller.mission_perception_log_path.read_text(),
            )

    def test_runtime_crop_spawner_uses_all_15_rows(self):
        class FakeClient:
            def __init__(self):
                self.spawned = []

            def simListAssets(self):
                return [
                    "SM_tdcrdbur_VarA",
                    "SM_tdcrdbur_VarB",
                    "SM_tdcrdbur_VarC",
                ]

            def simListSceneObjects(self, name_regex):
                return ["InstancedFoliageActor_0"]

            def simDestroyObject(self, object_name):
                return object_name.startswith("InstancedFoliageActor")

            def simSpawnObject(
                    self,
                    object_name,
                    asset_name,
                    pose,
                    scale,
                    physics_enabled=False,
                    is_blueprint=False,
            ):
                self.spawned.append((object_name, asset_name, pose, scale))
                return object_name

        grid = Grid(15, 12, task_mode="mixed", seed=20260913)
        controller = AirSimController(
            altitude=-5,
            row_spacing=2,
            column_spacing=5,
            scan_start_y=1.5,
        )
        controller.client = FakeClient()

        created = controller._spawn_presentation_crop_stations(grid)
        expected = 15 * 12

        self.assertEqual(created, expected)
        self.assertEqual(len(controller.client.spawned), expected)
        self.assertTrue(
            any(name.startswith("PresentationCrop_R15_")
                for name, _, _, _ in controller.client.spawned)
        )

    def test_screen_messages_can_be_hidden_without_visual_guides(self):
        class FakeClient:
            def __init__(self):
                self.console_commands = []

            def simRunConsoleCommand(self, command):
                self.console_commands.append(command)
                return True

        grid = Grid(1, 1, task_mode="uniform")
        with TemporaryDirectory() as directory:
            controller = AirSimController(
                presentation_mode=False,
                hide_screen_messages=True,
            )
            controller.crop_layout_path = Path(directory) / "layout.csv"
            controller.client = FakeClient()

            with contextlib.redirect_stdout(io.StringIO()):
                controller.prepare_presentation(grid, [Drone(0, 0, 0)])

        self.assertEqual(
            controller.client.console_commands,
            ["DisableAllScreenMessages"],
        )

    def test_downward_camera_preview_contains_labeled_panel(self):
        from PIL import Image

        image_bytes = io.BytesIO()
        Image.new("RGB", (80, 60), (70, 130, 55)).save(
            image_bytes,
            format="PNG",
        )
        panel = render_camera_preview(
            image_bytes.getvalue(),
            "Drone1",
            row=2,
            col=4,
            task_type="watering",
            analysis={
                "crop_texture_percent": 4.25,
                "detected_crop_color": "green",
                "detected_crop_state": "seedling",
                "visual_confidence_percent": 82.0,
                "relative_density_class": "sparse",
                "recommended_task": "planting",
            },
        )

        self.assertEqual(panel.size, (360, 320))
        self.assertEqual(panel.mode, "RGB")
        self.assertEqual(panel.getpixel((0, 0)), (255, 174, 55))

    def test_saved_scan_points_become_exact_flight_targets(self):
        class Position:
            def __init__(self, x, y, z):
                self.x_val = x
                self.y_val = y
                self.z_val = z

        class Pose:
            def __init__(self, x, y, z):
                self.position = Position(x, y, z)

        class FakeClient:
            positions = {
                "TargetPoint_0": (10.25, 20.50, 1.94),
                "TargetPoint_1": (10.25, 25.50, 1.96),
            }

            def simListSceneObjectsTags(self, name_regex):
                return [
                    ("TargetPoint_0", "CropScanPoint_R01_S01"),
                    ("TargetPoint_1", "CropScanPoint_R01_S02"),
                ]

            def simGetObjectPose(self, actor_name):
                return Pose(*self.positions[actor_name])

        grid = Grid(1, 2, task_mode="uniform")
        controller = AirSimController(
            altitude=-5,
            row_spacing=2,
            column_spacing=5,
            scan_start_y=1.5,
            require_saved_scan_points=True,
        )
        controller.client = FakeClient()

        indexed = controller._index_saved_scan_points(grid)

        self.assertEqual(indexed, 2)
        self.assertEqual(
            controller.grid_to_world(0, 0),
            (10.25, 20.50, -5),
        )
        self.assertEqual(
            controller.grid_to_world(0, 1),
            (10.25, 25.50, -5),
        )
        self.assertEqual(controller.grid_ground_z(0, 0), 1.94)
        self.assertEqual(controller.grid_ground_z(0, 1), 1.96)

    def test_mission_guides_use_saved_crop_surface_elevation(self):
        class FakeClient:
            def __init__(self):
                self.lines = []
                self.points = []

            def simPlotLineStrip(self, points, **kwargs):
                self.lines.append(points)

            def simPlotPoints(self, points, **kwargs):
                self.points.extend(points)

        grid = Grid(1, 2, task_mode="uniform")
        controller = AirSimController(
            row_spacing=2,
            column_spacing=5,
            scan_start_y=1.5,
        )
        controller.client = FakeClient()
        controller.saved_scan_points = {
            (0, 0): (10.25, 20.50),
            (0, 1): (10.25, 25.50),
        }
        controller.saved_scan_ground_z = {
            (0, 0): 1.94,
            (0, 1): 1.96,
        }

        controller._plot_mission_layout(grid, [])

        self.assertEqual(len(controller.client.lines), 1)
        self.assertAlmostEqual(
            controller.client.lines[0][0].z_val,
            1.94,
        )
        self.assertAlmostEqual(
            controller.client.lines[0][1].z_val,
            1.96,
        )
        self.assertEqual(
            [round(point.z_val, 2) for point in controller.client.points],
            [1.94, 1.96],
        )

    def test_required_saved_scan_points_reject_incomplete_layout(self):
        class FakeClient:
            def simListSceneObjectsTags(self, name_regex):
                return []

        grid = Grid(1, 2, task_mode="uniform")
        controller = AirSimController(require_saved_scan_points=True)
        controller.client = FakeClient()

        with self.assertRaisesRegex(RuntimeError, "Found 0/2"):
            controller._index_saved_scan_points(grid)

    def test_uav_is_fine_centered_before_crop_scan(self):
        class Command:
            def __init__(self, action=None):
                self.action = action

            def join(self):
                if self.action is not None:
                    self.action()

        class Position:
            def __init__(self, coordinates):
                self.x_val, self.y_val, self.z_val = coordinates

        class Kinematics:
            def __init__(self, coordinates):
                self.position = Position(coordinates)

        class State:
            def __init__(self, coordinates):
                self.kinematics_estimated = Kinematics(coordinates)

        class FakeClient:
            def __init__(self):
                self.position = [0.0, 4.2, -5.0]
                self.corrections = []

            def getMultirotorState(self, vehicle_name):
                return State(self.position)

            def hoverAsync(self, vehicle_name):
                return Command()

            def moveByVelocityAsync(
                    self, vx, vy, vz, duration, **kwargs
            ):
                self.corrections.append(
                    (vx, vy, vz, duration, kwargs)
                )

                def apply_velocity_correction():
                    # Simulate inertia that makes the real UAV travel farther
                    # than the nominal one-second velocity displacement.
                    response_gain = 2.6
                    self.position[:] = [
                        self.position[0] + vx * duration * response_gain,
                        self.position[1] + vy * duration * response_gain,
                        self.position[2] + vz * duration * response_gain,
                    ]

                return Command(apply_velocity_correction)

        controller = AirSimController(
            altitude=-5,
            scan_start_y=1.5,
            arrival_tolerance_m=0.10,
        )
        controller.client = FakeClient()
        controller.vehicles = ["Drone1"]
        controller.saved_scan_points = {(0, 0): (0.0, 1.5)}
        drone = Drone(0, 0, 0)

        with contextlib.redirect_stdout(io.StringIO()):
            controller._settle_drones_at_cells([(drone, 0, 0)])

        self.assertGreaterEqual(len(controller.client.corrections), 1)
        self.assertAlmostEqual(
            controller.client.corrections[0][1], 0.06
        )
        self.assertLessEqual(
            controller.last_cell_alignment_errors["Drone1"],
            controller.arrival_tolerance_m,
        )

    def test_rendered_actor_pose_is_used_for_world_alignment(self):
        class Position:
            def __init__(self, x, y, z):
                self.x_val = x
                self.y_val = y
                self.z_val = z

        class Pose:
            position = Position(6.25, 21.75, -5.1)

        class FakeClient:
            def simGetObjectPose(self, vehicle_name):
                return Pose()

            def getMultirotorState(self, vehicle_name):
                raise AssertionError(
                    "Local telemetry should not replace the rendered pose."
                )

        controller = AirSimController()
        controller.client = FakeClient()

        self.assertEqual(
            controller._get_world_position("Drone1"),
            (6.25, 21.75, -5.1),
        )

    def test_altitude_variation_does_not_disturb_horizontal_alignment(self):
        class Command:
            def join(self):
                pass

        class Position:
            x_val = 0.0
            y_val = 4.5
            z_val = -4.4

        class Kinematics:
            position = Position()

        class State:
            kinematics_estimated = Kinematics()

        class FakeClient:
            def __init__(self):
                self.correction_count = 0

            def getMultirotorState(self, vehicle_name):
                return State()

            def hoverAsync(self, vehicle_name):
                return Command()

            def moveByVelocityAsync(self, *args, **kwargs):
                self.correction_count += 1
                return Command()

        controller = AirSimController(
            altitude=-5,
            scan_start_y=1.5,
            arrival_tolerance_m=0.10,
        )
        controller.client = FakeClient()
        controller.vehicles = ["Drone1"]
        controller.saved_scan_points = {(0, 0): (0.0, 1.5)}

        with contextlib.redirect_stdout(io.StringIO()):
            controller._settle_drones_at_cells([(Drone(0, 0, 0), 0, 0)])

        self.assertEqual(controller.client.correction_count, 0)
        self.assertEqual(
            controller.last_cell_alignment_errors["Drone1"],
            0.0,
        )

    def test_row_change_climbs_crosses_and_descends_safely(self):
        class Command:
            def join(self):
                return None

        class Position:
            def __init__(self, coordinates):
                self.x_val, self.y_val, self.z_val = coordinates

        class Kinematics:
            def __init__(self, coordinates):
                self.position = Position(coordinates)

        class State:
            def __init__(self, coordinates):
                self.kinematics_estimated = Kinematics(coordinates)

        class FakeClient:
            def __init__(self):
                self.positions = {
                    "Drone1": [0.0, 9.5, -3.0],
                    "Drone2": [0.0, 4.5, -3.0],
                }
                self.moves = []

            def getMultirotorState(self, vehicle_name):
                return State(self.positions[vehicle_name])

            def moveToPositionAsync(
                    self, x, y, z, velocity, *, vehicle_name, **kwargs
            ):
                self.moves.append((vehicle_name, x, y, z, velocity))
                self.positions[vehicle_name] = [x, y, z]
                return Command()

        controller = AirSimController(
            altitude=-3,
            velocity=2,
            row_spacing=2,
            column_spacing=5,
            scan_start_y=1.5,
            row_transfer_altitude=-6,
        )
        controller.client = FakeClient()
        controller.vehicles = ["Drone1", "Drone2"]
        controller._settle_drones_at_cells = lambda planned_moves: None
        controller._record_round_telemetry = lambda planned_moves: None

        with contextlib.redirect_stdout(io.StringIO()):
            controller.move_drones_to_cells([
                (Drone(0, 0, 1), 3, 1),
                (Drone(1, 1, 0), 1, 1),
            ])

        drone1_moves = [
            move for move in controller.client.moves if move[0] == "Drone1"
        ]
        drone2_moves = [
            move for move in controller.client.moves if move[0] == "Drone2"
        ]
        self.assertEqual(
            drone1_moves,
            [
                ("Drone1", 0.0, 9.5, -6.0, 2),
                ("Drone1", 6, 9.5, -6.0, 2),
                ("Drone1", 6, 9.5, -3, 2),
            ],
        )
        self.assertEqual(
            drone2_moves,
            [("Drone2", 0, 9.5, -3, 2)],
        )

    def test_row_transfer_altitude_requires_safe_vertical_separation(self):
        with self.assertRaisesRegex(ValueError, "at least 1.5 m above"):
            AirSimController(
                altitude=-3,
                row_transfer_altitude=-4,
            )


class FailedUavAirSimBehaviorTests(unittest.TestCase):
    class Command:
        def join(self):
            return None

    class Position:
        def __init__(self, x, y, z):
            self.x_val = x
            self.y_val = y
            self.z_val = z

    class Collision:
        has_collided = False
        time_stamp = 0
        object_name = ""

    class Client:
        def __init__(self):
            self.positions = {
                "Drone1": [4.0, 9.0, -3.0],
                "Drone2": [2.0, 5.0, -3.0],
            }
            self.moves = []
            self.arm_calls = []
            self.api_calls = []

        def getMultirotorState(self, vehicle_name):
            position = FailedUavAirSimBehaviorTests.Position(
                *self.positions[vehicle_name]
            )
            kinematics = type("Kinematics", (), {"position": position})()
            return type("State", (), {"kinematics_estimated": kinematics})()

        def moveToPositionAsync(
                self, x, y, z, velocity, *, vehicle_name, **kwargs
        ):
            self.moves.append((vehicle_name, x, y, z, velocity))
            self.positions[vehicle_name] = [x, y, z]
            return FailedUavAirSimBehaviorTests.Command()

        def simGetCollisionInfo(self, vehicle_name):
            return FailedUavAirSimBehaviorTests.Collision()

        def armDisarm(self, armed, *, vehicle_name):
            self.arm_calls.append((vehicle_name, armed))

        def enableApiControl(self, enabled, *, vehicle_name):
            self.api_calls.append((vehicle_name, enabled))

    def test_controlled_failure_descent_grounds_and_releases_uav(self):
        controller = AirSimController(
            altitude=-3,
            failed_uav_behavior="controlled_descent",
            failed_uav_ground_z=-0.35,
            failed_uav_descent_velocity=0.75,
        )
        controller.client = self.Client()
        controller.vehicles = ["Drone1"]
        drone = Drone(0, 2, 4)

        with contextlib.redirect_stdout(io.StringIO()):
            completed = controller.hold_failed_drone(drone)

        self.assertTrue(completed)
        self.assertEqual(
            controller.client.moves,
            [("Drone1", 4.0, 9.0, -0.35, 0.75)],
        )
        self.assertEqual(controller.client.arm_calls, [("Drone1", False)])
        self.assertEqual(controller.client.api_calls, [("Drone1", False)])
        self.assertIn("Drone1", controller.grounded_failed_vehicles)
        metrics = controller.get_airsim_metrics()
        self.assertEqual(metrics["failed_uav_behavior"], "controlled_descent")
        self.assertTrue(metrics["failed_uav_grounded"])

    def test_unknown_failed_uav_behavior_is_rejected(self):
        with self.assertRaises(ValueError):
            AirSimController(failed_uav_behavior="fall_from_sky")

    def test_grounded_failed_uav_is_excluded_from_return_home(self):
        controller = AirSimController(
            altitude=-3,
            failed_uav_behavior="controlled_descent",
        )
        controller.client = self.Client()
        controller.vehicles = ["Drone1", "Drone2"]
        controller.grounded_failed_vehicles.add("Drone1")
        returned_drone_ids = []
        controller.return_drones_home = lambda drones: returned_drone_ids.extend(
            drone.drone_id for drone in drones
        )

        with contextlib.redirect_stdout(io.StringIO()):
            completed = controller.close([Drone(0, 0, 0), Drone(1, 1, 0)])

        self.assertTrue(completed)
        self.assertEqual(returned_drone_ids, [1])
        self.assertTrue(
            all(move[0] == "Drone2" for move in controller.client.moves)
        )


class PlannerTests(unittest.TestCase):
    def _run_quietly(self, grid, drones, planner):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_simulation(grid, drones, planner)

    def test_lp_assigns_distinct_lanes_and_completes(self):
        grid = Grid(3, 4, task_mode="mixed", seed=7)
        drones = [Drone(index, index, 0) for index in range(3)]
        planner = LPPlanner(grid, drones, sweep_axis="row")

        results = self._run_quietly(grid, drones, planner)

        self.assertEqual(results["coverage"], 100.0)
        self.assertEqual(
            results["inspection_tasks"]
            + results["watering_tasks"]
            + results["planting_tasks"],
            12,
        )
        self.assertEqual(
            {drone.path[0][0] for drone in drones},
            {0, 1, 2},
        )
        for drone in drones:
            self.assertTrue(all(row == drone.drone_id for row, _ in drone.path))

    def test_lp_helpers_finish_a_frozen_agents_lane(self):
        grid = Grid(3, 4, task_mode="uniform")
        drones = [Drone(index, index, 0) for index in range(3)]
        drones[2].freeze()
        planner = LPPlanner(grid, drones, sweep_axis="row")

        results = self._run_quietly(grid, drones, planner)

        self.assertEqual(results["coverage"], 100.0)
        self.assertTrue(any(row == 2 for drone in drones[:2] for row, _ in drone.path))

    def test_six_row_failure_mission_is_completed_by_two_active_drones(self):
        grid = Grid(6, 12, task_mode="mixed", seed=21)
        drones = [Drone(index, index, 0) for index in range(3)]
        drones[2].freeze()
        planner = LPPlanner(grid, drones, sweep_axis="row")

        results = self._run_quietly(grid, drones, planner)

        self.assertEqual(results["coverage"], 100.0)
        self.assertEqual(
            results["inspection_tasks"]
            + results["watering_tasks"]
            + results["planting_tasks"],
            72,
        )
        self.assertEqual(drones[2].path, [(2, 0)])
        for drone in drones[:2]:
            for source, target in zip(drone.path, drone.path[1:]):
                if source[0] != target[0]:
                    self.assertIn(source[1], (0, 11))

    def test_lp_recovers_from_failure_injected_during_mission(self):
        grid = Grid(6, 12, task_mode="mixed", seed=20260906)
        drones = [Drone(index, index, 0) for index in range(3)]
        planner = LPPlanner(grid, drones, sweep_axis="row")

        with contextlib.redirect_stdout(io.StringIO()):
            results = run_simulation(
                grid,
                drones,
                planner,
                failure_drone_id=2,
                failure_after_completed_cells=12,
            )

        self.assertTrue(results["failure_injected"])
        self.assertEqual(results["configured_failure_after_cells"], 12)
        self.assertGreaterEqual(results["completed_cells_at_failure"], 12)
        self.assertEqual(results["failed_drone"], 3)
        self.assertEqual(results["failure_lane"], 2)
        self.assertEqual(results["abandoned_cells_at_failure"], 8)
        self.assertEqual(results["coverage"], 100.0)
        self.assertEqual(
            results["inspection_tasks"]
            + results["watering_tasks"]
            + results["planting_tasks"],
            72,
        )
        self.assertIsNotNone(results["recovery_time"])
        self.assertIsNotNone(results["recovery_simulated_time"])
        self.assertIn(results["recovery_helper_drone"], (1, 2))
        self.assertEqual(results["recovery_cell"][0], 2)
        self.assertTrue(drones[2].is_frozen)

    def test_pcp_does_not_help_a_frozen_agent(self):
        grid = Grid(3, 4, task_mode="uniform")
        drones = [Drone(index, index, 0) for index in range(3)]
        drones[2].freeze()
        planner = PCPPlanner(grid, drones, sweep_axis="row")

        results = self._run_quietly(grid, drones, planner)

        self.assertLess(results["coverage"], 100.0)
        self.assertAlmostEqual(results["coverage"], 100.0 * 8 / 12)

    def test_airsim_contract_keeps_three_drones_on_three_farm_rows(self):
        class FakeAirSimController:
            def __init__(self):
                self.moves = []
                self.scans = []
                self.closed = False

            def connect(self):
                return True

            def enable_drones(self, drones):
                pass

            def move_drones_to_cells(self, moves):
                self.moves.extend(
                    (drone.drone_id, row, col)
                    for drone, row, col in moves
                )

            def capture_crop_images(self, moves):
                self.scans.extend(
                    (drone.drone_id, row, col, task)
                    for drone, row, col, task in moves
                )
                return [
                    {
                        "drone_id": drone.drone_id,
                        "row": row,
                        "column": col,
                        "action": "inspection",
                        "analysis": {
                            "detected_crop_color": "red",
                            "detected_crop_state": "mature",
                            "visual_confidence_percent": 80.0,
                        },
                    }
                    for drone, row, col, _ in moves
                ]

            def close(self, drones):
                self.closed = True

            def get_airsim_metrics(self):
                return {
                    "physical_distance_m": 0.0,
                    "airsim_collisions": 0,
                    "images_captured": len(self.scans),
                    "mean_crop_texture_percent": 0.0,
                    "perceived_sparse_cells": 0,
                    "perceived_moderate_cells": 0,
                    "perceived_dense_cells": 0,
                }

        grid = Grid(3, 12, task_mode="mixed", seed=9)
        drones = [Drone(index, index, 0) for index in range(3)]
        planner = LPPlanner(grid, drones, sweep_axis="row")
        controller = FakeAirSimController()

        with contextlib.redirect_stdout(io.StringIO()):
            results = run_simulation(
                grid,
                drones,
                planner,
                airsim_controller=controller,
                use_airsim=True,
            )

        self.assertEqual(results["coverage"], 100.0)
        self.assertEqual(len(controller.scans), 36)
        self.assertEqual(results["inspection_tasks"], 36)
        self.assertEqual(results["watering_tasks"], 0)
        self.assertEqual(results["planting_tasks"], 0)
        self.assertTrue(controller.closed)
        for drone_id, row, _, _ in controller.scans:
            self.assertEqual(drone_id, row)

    def test_full_field_lp_covers_15_rows_and_changes_at_ends(self):
        grid = Grid(15, 12, task_mode="uniform")
        drones = [Drone(index, index, 0) for index in range(3)]
        planner = LPPlanner(grid, drones, sweep_axis="row")

        results = self._run_quietly(grid, drones, planner)

        self.assertEqual(results["coverage"], 100.0)
        self.assertEqual(results["inspection_tasks"], 180)
        self.assertEqual(results["collisions"], 0)

        for drone in drones:
            for source, target in zip(drone.path, drone.path[1:]):
                if source[0] != target[0]:
                    self.assertIn(source[1], (0, 11))

    def test_lp_transfers_three_drone_batch_to_next_rows_together(self):
        grid = Grid(6, 4, task_mode="uniform")
        drones = [Drone(index, index, 3) for index in range(3)]
        planner = LPPlanner(grid, drones, sweep_axis="row")

        for row in range(3):
            for col in range(4):
                grid.mark_visited(row, col)
            drones[row].committed_lane = row
            drones[row].sweep_direction = 1

        transfer_moves = [
            planner.get_next_move(drone)
            for drone in drones
        ]

        self.assertEqual(
            transfer_moves,
            [(3, 3), (4, 3), (5, 3)],
        )

        for drone, target in zip(drones, transfer_moves):
            drone.move_to(*target)
            grid.mark_visited(*target)

        reverse_sweep_moves = [
            planner.get_next_move(drone)
            for drone in drones
        ]
        self.assertEqual(
            reverse_sweep_moves,
            [(3, 2), (4, 2), (5, 2)],
        )

    def test_failure_helper_and_peer_start_next_rows_together(self):
        grid = Grid(6, 12, task_mode="uniform")
        drones = [Drone(index, index, 0) for index in range(3)]
        planner = LPPlanner(grid, drones, sweep_axis="row")

        # Drone3 failed after completing the first four stations of row 3.
        # Drone1 recovered its remaining stations and has already selected
        # row 5; Drone2 completed row 4 and is ready to select row 6. Both
        # active UAVs are now at station 1 and must transfer together.
        for row in range(4):
            for col in range(12):
                grid.mark_visited(row, col)

        drones[0].move_to(2, 0)
        drones[0].committed_lane = 4
        drones[0].sweep_direction = 1
        drones[1].move_to(3, 0)
        drones[1].committed_lane = 3
        drones[1].sweep_direction = -1
        drones[2].freeze()

        transfer_moves = [
            planner.get_next_move(drone)
            for drone in drones[:2]
        ]

        self.assertEqual(transfer_moves, [(4, 0), (5, 0)])

    def test_nearest_uav_takes_last_row_without_crossing_hovering_peer(self):
        grid = Grid(6, 12, task_mode="uniform")
        drones = [Drone(index, index, 0) for index in range(3)]
        planner = LPPlanner(grid, drones, sweep_axis="row")

        # This is the middle-failure boundary state: Drone1 has completed
        # row 4, Drone2 has completed row 5, and failed Drone3 is grounded.
        # Only row 6 remains. Sending Drone1 from row 4 to row 6 would cross
        # directly through Drone2 hovering on row 5 at station 1.
        for row in range(5):
            for col in range(12):
                grid.mark_visited(row, col)

        drones[0].move_to(3, 0)
        drones[0].committed_lane = 3
        drones[0].sweep_direction = -1
        drones[1].move_to(4, 0)
        drones[1].committed_lane = 4
        drones[1].sweep_direction = -1
        drones[2].freeze()

        transfer_moves = [
            planner.get_next_move(drone)
            for drone in drones[:2]
        ]

        self.assertEqual(transfer_moves, [None, (5, 0)])

    def test_middle_failure_keeps_active_uavs_in_separate_rows(self):
        grid = Grid(6, 12, task_mode="uniform")
        drones = [Drone(index, index, 0) for index in range(3)]
        planner = LPPlanner(grid, drones, sweep_axis="row")

        with contextlib.redirect_stdout(io.StringIO()):
            results = run_simulation(
                grid,
                drones,
                planner,
                failure_drone_id=2,
                failure_after_completed_cells=36,
            )

        final_row_visitors = {
            drone.drone_id
            for drone in drones
            if any(row == 5 for row, _, _ in drone.visited_cells)
        }
        self.assertEqual(results["coverage"], 100.0)
        self.assertEqual(results["collisions"], 0)
        self.assertEqual(results["revisit_count"], 0)
        self.assertEqual(results["abandoned_cells_at_failure"], 0)
        self.assertIsNone(results["recovery_time"])
        self.assertEqual(final_row_visitors, {1})

    def test_full_field_pcp_covers_fixed_preassigned_rows(self):
        grid = Grid(15, 12, task_mode="uniform")
        drones = [Drone(index, index, 0) for index in range(3)]
        planner = PCPPlanner(grid, drones, sweep_axis="row")

        results = self._run_quietly(grid, drones, planner)

        self.assertEqual(results["coverage"], 100.0)
        self.assertEqual(results["inspection_tasks"], 180)
        self.assertEqual(results["collisions"], 0)
        self.assertEqual(results["revisit_count"], 0)

        for drone in drones:
            assigned_rows = set(range(drone.drone_id, 15, 3))
            scanned_rows = {
                row
                for row, col in drone.path
                if grid.is_visited(row, col)
            }
            self.assertTrue(assigned_rows.issubset(scanned_rows))
            self.assertEqual(len(drone.visited_cells), 60)
            self.assertTrue(
                all(
                    task_type == "inspection"
                    for _, _, task_type in drone.visited_cells
                )
            )
            for source, target in zip(drone.path, drone.path[1:]):
                if source[0] != target[0]:
                    self.assertIn(source[1], (0, 11))

    def test_pcp_transfers_to_next_assigned_row_at_same_field_end(self):
        grid = Grid(6, 12, task_mode="uniform")
        drones = [Drone(index, index, 0) for index in range(3)]
        planner = PCPPlanner(grid, drones, sweep_axis="row")

        for row in range(3):
            for col in range(12):
                grid.mark_visited(row, col)
        for drone in drones:
            drone.move_to(drone.drone_id, 11)
            drone.committed_lane = drone.drone_id
            drone.sweep_direction = 1

        transfer_moves = [planner.get_next_move(drone) for drone in drones]

        self.assertEqual(transfer_moves, [(3, 11), (4, 11), (5, 11)])

    def test_motion_speed_and_task_delay_change_simulated_time(self):
        def run(speed, delay):
            grid = Grid(1, 3, task_mode="uniform")
            drones = [Drone(0, 0, 0)]
            planner = LPPlanner(grid, drones, sweep_axis="row")
            with contextlib.redirect_stdout(io.StringIO()):
                return run_simulation(
                    grid,
                    drones,
                    planner,
                    movement_speed_cells_per_second=speed,
                    simulated_task_delay=delay,
                )

        slow = run(1.0, 0.0)
        fast = run(2.0, 0.0)
        delayed = run(2.0, 0.5)

        self.assertAlmostEqual(slow["simulated_time"], 2.0)
        self.assertAlmostEqual(fast["simulated_time"], 1.0)
        self.assertAlmostEqual(delayed["simulated_time"], 2.5)

    def test_invalid_motion_settings_are_rejected(self):
        grid = Grid(1, 1, task_mode="uniform")
        drones = [Drone(0, 0, 0)]
        planner = LPPlanner(grid, drones, sweep_axis="row")

        with self.assertRaises(ValueError):
            run_simulation(
                grid,
                drones,
                planner,
                movement_speed_cells_per_second=0,
            )
        with self.assertRaises(ValueError):
            run_simulation(
                grid,
                drones,
                planner,
                simulated_task_delay=-0.1,
            )


if __name__ == "__main__":
    unittest.main()
