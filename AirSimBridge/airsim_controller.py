import csv
import copy
import math
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cosysairsim as airsim

from Perception.crop_analyzer import CropAnalyzer
from Experiments.crop_layout import build_crop_layout, export_crop_layout


class AirSimController:
    def __init__(
            self,
            altitude=-5,
            velocity=3,
            cell_size=2,
            row_spacing=None,
            column_spacing=None,
            scan_start_y=0,
            presentation_mode=False,
            hide_screen_messages=False,
            spawn_presentation_crops=False,
            show_camera_preview=False,
            camera_preview_topmost=True,
            require_saved_scan_points=False,
            arrival_tolerance_m=0.20,
            alignment_velocity=0.60,
            alignment_correction_attempts=8,
            alignment_proportional_gain=0.20,
            failed_uav_behavior="hold",
            failed_uav_ground_z=-0.35,
            failed_uav_descent_velocity=0.75,
            row_transfer_altitude=None,
            row_transfer_vertical_spacing=1.5,
            minimum_uav_separation_m=2.5,
    ):
        self.altitude = altitude
        self.velocity = velocity
        # cell_size is retained for older scripts. New missions can set the
        # cross-row and along-row distances independently.
        self.cell_size = cell_size
        self.row_spacing = (
            cell_size if row_spacing is None else row_spacing
        )
        self.column_spacing = (
            cell_size if column_spacing is None else column_spacing
        )
        self.scan_start_y = scan_start_y
        self.row_yaw_degrees = 90
        self.presentation_mode = presentation_mode
        self.hide_screen_messages = hide_screen_messages
        self.spawn_presentation_crops = spawn_presentation_crops
        self.show_camera_preview = show_camera_preview
        self.camera_preview_topmost = camera_preview_topmost
        self.camera_preview = None
        self.camera_preview_disabled = False
        self.require_saved_scan_points = require_saved_scan_points
        self.saved_scan_points = {}
        self.saved_scan_ground_z = {}
        if arrival_tolerance_m <= 0:
            raise ValueError("arrival_tolerance_m must be positive.")
        if alignment_velocity <= 0:
            raise ValueError("alignment_velocity must be positive.")
        if alignment_correction_attempts < 1:
            raise ValueError(
                "alignment_correction_attempts must be at least one."
            )
        if not 0 < alignment_proportional_gain <= 1:
            raise ValueError(
                "alignment_proportional_gain must be in (0, 1]."
            )
        if failed_uav_behavior not in ("hold", "controlled_descent"):
            raise ValueError(
                "failed_uav_behavior must be 'hold' or "
                "'controlled_descent'."
            )
        if failed_uav_descent_velocity <= 0:
            raise ValueError(
                "failed_uav_descent_velocity must be positive."
            )
        if row_transfer_vertical_spacing <= 0:
            raise ValueError(
                "row_transfer_vertical_spacing must be positive."
            )
        if minimum_uav_separation_m < 0:
            raise ValueError(
                "minimum_uav_separation_m cannot be negative. Use 0 to "
                "disable scan-target staggering."
            )
        if (
                row_transfer_altitude is not None
                and altitude - row_transfer_altitude < 1.5
        ):
            raise ValueError(
                "row_transfer_altitude must be at least 1.5 m above the "
                "crop-scanning altitude in NED coordinates."
            )
        self.arrival_tolerance_m = arrival_tolerance_m
        self.alignment_velocity = alignment_velocity
        self.alignment_correction_attempts = alignment_correction_attempts
        self.alignment_proportional_gain = alignment_proportional_gain
        self.last_cell_alignment_errors = {}
        self.failed_uav_behavior = failed_uav_behavior
        self.failed_uav_ground_z = failed_uav_ground_z
        self.failed_uav_descent_velocity = failed_uav_descent_velocity
        self.row_transfer_altitude = row_transfer_altitude
        self.row_transfer_vertical_spacing = row_transfer_vertical_spacing
        self.minimum_uav_separation_m = minimum_uav_separation_m
        self.grounded_failed_vehicles = set()
        self.failed_vehicle_outcomes = {}

        self.client = airsim.MultirotorClient()
        self.vehicles = []
        self.physical_distance_m = {}
        self.last_positions = {}
        self.collision_counts = {}
        self.last_collision_timestamps = {}
        self.images_captured = 0
        self.crop_analyzer = CropAnalyzer()
        self.perception_records = []
        self.landing_completed = False
        # Parallel independent-execution workers share these CSV files. Keep each
        # append operation intact so simultaneous UAV captures cannot create
        # duplicate headers or interleaved rows.
        self._file_write_lock = threading.RLock()

        self.project_root = Path(__file__).resolve().parents[1]
        self.mission_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.scan_directory = (
            self.project_root / "logs" / "crop_scans" / self.mission_id
        )
        self.inspection_log_path = (
            self.project_root / "logs" / "crop_inspections.csv"
        )
        self.scan_pose_log_path = (
            self.project_root / "logs" / "crop_scan_positions.csv"
        )
        self.perception_log_path = (
            self.project_root / "logs" / "crop_perception_v2.csv"
        )
        self.mission_perception_log_path = (
            self.scan_directory / "perception_results.csv"
        )
        self.crop_layout_path = (
            self.project_root / "logs" / "presentation_crop_layout.csv"
        )

        # Initial vehicle positions from settings.json.
        # These offsets let every drone use the same global farm grid.
        self.spawn_offsets = {
            "Drone1": (0, -3, 0),
            "Drone2": (2, -3, 0),
            "Drone3": (4, -3, 0),
        }

    def create_parallel_worker(self, drone):
        """Create one independent AirSim RPC controller for a UAV worker.

        Independent workload missions use one single-thread executor per UAV.
        A separate RPC client is required because AirSim's msgpack client is
        not safe to drive concurrently from several Python threads.  Static
        mission geometry is shared read-only, while telemetry and perception
        counters remain private until they are merged into the main
        controller at mission completion.
        """
        worker = copy.copy(self)
        worker.client = airsim.MultirotorClient()
        worker.vehicles = list(self.vehicles)
        worker.show_camera_preview = False
        worker.camera_preview = None
        worker.camera_preview_disabled = True
        worker.physical_distance_m = {}
        worker.last_positions = {}
        worker.collision_counts = {}
        worker.last_collision_timestamps = {}
        worker.images_captured = 0
        worker.crop_analyzer = CropAnalyzer()
        worker.perception_records = []
        worker.landing_completed = False

        # Give every UAV a permanent protected crossing altitude.  Separate
        # workers may initiate row changes at the same instant, so allocating
        # by drone ID replaces the old per-batch altitude ordering.
        if self.row_transfer_altitude is not None:
            worker.row_transfer_altitude = (
                self.row_transfer_altitude
                - drone.drone_id * self.row_transfer_vertical_spacing
            )

        worker._initialize_telemetry([drone])
        return worker

    def merge_parallel_worker_metrics(self, workers):
        """Merge independent UAV worker telemetry into mission metrics."""
        for worker in workers:
            self.physical_distance_m.update(worker.physical_distance_m)
            self.last_positions.update(worker.last_positions)
            self.collision_counts.update(worker.collision_counts)
            self.last_collision_timestamps.update(
                worker.last_collision_timestamps
            )
            self.images_captured += worker.images_captured
            self.perception_records.extend(worker.perception_records)

    def connect(self):
        """Connect to Cosys-AirSim and discover available vehicles."""
        self.client.confirmConnection()
        available = self.client.listVehicles()

        # Use explicit ordering so drone_id always maps predictably.
        expected = ["Drone1", "Drone2", "Drone3"]
        self.vehicles = [
            vehicle for vehicle in expected
            if vehicle in available
        ]

        print("Connected to Cosys-AirSim.")
        print(f"Available vehicles: {available}")
        print(f"Configured vehicles: {self.vehicles}")

        return len(self.vehicles) > 0

    def prepare_presentation(self, grid, drones):
        """Export the proposal layout and add unobtrusive mission guides."""
        # Always export the reproducible design coordinates first. Runtime
        # scan-point calibration is deliberately kept out of this source CSV
        # so rebuilding the saved Unreal level can never accumulate offsets.
        self.saved_scan_points = {}
        self.saved_scan_ground_z = {}
        layout_path = export_crop_layout(
            grid,
            self,
            self.crop_layout_path,
        )

        if self.presentation_mode or self.require_saved_scan_points:
            self._index_saved_scan_points(grid)

        first_x, first_y, _ = self.grid_to_world(0, 0)
        last_x, last_y, _ = self.grid_to_world(
            grid.rows - 1,
            grid.cols - 1,
        )
        print(
            f"Crop layout exported: {layout_path} "
            f"({grid.rows} rows x {grid.cols} stations)."
        )
        print(
            "Coverage bounds: "
            f"row centers X={first_x:g}..{last_x:g} m; "
            f"station centers Y={first_y:g}..{last_y:g} m."
        )

        # Screen-message suppression is useful for clean recordings even when
        # the optional lane/station overlays are disabled.  Keep it independent
        # of presentation_mode so the failure demo can show the physical farm
        # without Unreal/AirSim status text covering the image.
        if self.hide_screen_messages:
            try:
                self.client.simRunConsoleCommand("DisableAllScreenMessages")
                print("Unreal screen messages hidden for the mission recording.")
            except Exception as error:
                print(f"Screen-message warning: {error}")

        if not self.presentation_mode:
            return

        try:
            self.client.simFlushPersistentMarkers()
            self._remove_runtime_presentation_crops()
            self._plot_mission_layout(grid, drones)
            if self.spawn_presentation_crops:
                self._spawn_presentation_crop_stations(grid)
            print(
                "Presentation mode enabled: flight lanes and crop stations "
                "are marked in the Unreal world."
            )
        except Exception as error:
            print(f"Presentation-guide warning: {error}")

    def _index_saved_scan_points(self, grid):
        """Use the level's invisible crop anchors as exact UAV targets."""
        tag_pattern = r"CropScanPoint_R[0-9]+_S[0-9]+"
        try:
            tagged_actors = self.client.simListSceneObjectsTags(tag_pattern)
        except Exception as error:
            if self.require_saved_scan_points:
                raise RuntimeError(
                    "Could not read the saved crop scan-point anchors. "
                    "Rebuild the presentation farm before flying."
                ) from error
            print(f"Crop scan-point warning: {error}")
            return 0

        indexed = {}
        indexed_ground_z = {}
        for actor_name, tag in tagged_actors:
            match = re.fullmatch(
                r"CropScanPoint_R([0-9]+)_S([0-9]+)",
                tag,
            )
            if match is None:
                continue

            row = int(match.group(1)) - 1
            column = int(match.group(2)) - 1
            if not (0 <= row < grid.rows and 0 <= column < grid.cols):
                continue

            pose = self.client.simGetObjectPose(actor_name)
            x = float(pose.position.x_val)
            y = float(pose.position.y_val)
            z = float(pose.position.z_val)
            if all(math.isfinite(value) for value in (x, y, z)):
                indexed[(row, column)] = (x, y)
                indexed_ground_z[(row, column)] = z

        expected = grid.rows * grid.cols
        if len(indexed) != expected:
            message = (
                f"Found {len(indexed)}/{expected} saved crop scan-point "
                "anchors. Run build_presentation_farm.py in Unreal before "
                "starting this mission."
            )
            if self.require_saved_scan_points:
                raise RuntimeError(message)
            print(f"Crop scan-point warning: {message}")
            return 0

        self.saved_scan_points = indexed
        self.saved_scan_ground_z = indexed_ground_z
        ground_values = list(indexed_ground_z.values())
        print(
            f"Flight alignment verified against {len(indexed)} exact "
            "saved crop scan-point anchors; ground guides use saved "
            f"surface Z={min(ground_values):.2f}.."
            f"{max(ground_values):.2f} m."
        )
        return len(indexed)

    def _remove_runtime_presentation_crops(self):
        """Remove obsolete runtime wheat objects from the current Play world."""
        try:
            object_names = self.client.simListSceneObjects(
                r"PresentationCrop_.*"
            )
        except Exception as error:
            print(f"Runtime-crop cleanup warning: {error}")
            return 0

        removed = 0
        for object_name in object_names:
            try:
                if self.client.simDestroyObject(object_name):
                    removed += 1
            except Exception:
                continue

        if removed:
            print(
                f"Removed {removed} obsolete runtime wheat crop objects."
            )
        return removed

    def _spawn_presentation_crop_stations(self, grid):
        """Spawn one centered crop at every logical station in the grid."""
        self._remove_legacy_foliage_for_presentation()

        asset_names = self.client.simListAssets()
        crop_assets = sorted(
            asset_name for asset_name in asset_names
            if "sm_tdcrdbur_var" in asset_name.lower()
        )
        if not crop_assets:
            print(
                "Presentation-crop warning: no Wheat Grass static-mesh "
                "assets were reported by AirSim."
            )
            return 0

        # The task states use different mesh variations and sizes. Exactly one
        # crop is placed at each station so neighbouring crop clusters do not
        # fill the downward camera image and make every station appear dense.
        task_asset_offsets = {
            "inspection": 4,
            "watering": 2,
            "planting": 0,
        }
        created = 0
        seedling_stations = 0

        for record in build_crop_layout(grid, self):
            cluster_size = int(record["cluster_size"])
            if record["task_type"] == "planting":
                seedling_stations += 1

            for instance_index in range(cluster_size):
                object_name = (
                    f"PresentationCrop_R{record['row_label']:02d}_"
                    f"S{record['station_label']:02d}"
                )
                try:
                    self.client.simDestroyObject(object_name)
                except Exception:
                    pass

                asset_name = crop_assets[
                    (
                        task_asset_offsets[record["task_type"]]
                        + int(record["row"])
                        + int(record["column"])
                        + instance_index
                    ) % len(crop_assets)
                ]
                pose = airsim.Pose(
                    airsim.Vector3r(
                        float(record["world_x_m"]),
                        float(record["world_y_m"]),
                        -0.10,
                    ),
                    airsim.Quaternionr(),
                )
                scale_value = float(record["crop_scale"])
                scale = airsim.Vector3r(
                    scale_value,
                    scale_value,
                    scale_value,
                )
                spawned_name = self.client.simSpawnObject(
                    object_name,
                    asset_name,
                    pose,
                    scale,
                    physics_enabled=False,
                    is_blueprint=False,
                )
                if spawned_name:
                    created += 1

        print(
            "Runtime crop layout ready: "
            f"{grid.rows} rows, {grid.rows * grid.cols} logical stations, "
            f"{created} centered crop models (one per station), including "
            f"{seedling_stations} small planting seedlings."
        )
        return created

    def _remove_legacy_foliage_for_presentation(self):
        """Remove old painted foliage from the temporary Play world only."""
        try:
            foliage_actors = self.client.simListSceneObjects(
                ".*InstancedFoliageActor.*"
            )
        except Exception as error:
            print(f"Legacy-foliage warning: {error}")
            return 0

        removed = 0
        hidden = 0
        for actor_name in foliage_actors:
            try:
                if self.client.simDestroyObject(actor_name):
                    removed += 1
                    continue
            except Exception:
                pass

            # Instanced foliage actors cannot always be destroyed through the
            # AirSim object API. Scaling their actor root to nearly zero is a
            # safe fallback that affects only the temporary Play world.
            try:
                if self.client.simSetObjectScale(
                        actor_name,
                        airsim.Vector3r(0.001, 0.001, 0.001),
                ):
                    hidden += 1
            except Exception:
                continue

        if foliage_actors:
            print(
                "Presentation cleanup: removed or hidden "
                f"{removed + hidden}/{len(foliage_actors)} legacy foliage "
                "actors in the temporary simulation world."
            )
        return removed + hidden

    def _plot_mission_layout(self, grid, drones):
        """Draw unobtrusive ground guides for lanes and station centers."""
        lane_color = [0.85, 0.85, 0.85, 0.40]
        station_points = []

        for row in range(grid.rows):
            lane_points = []
            for col in range(grid.cols):
                world_x, world_y, _ = self.grid_to_world(row, col)
                point = airsim.Vector3r(
                    world_x,
                    world_y,
                    self.grid_ground_z(row, col),
                )
                lane_points.append(point)
                station_points.append(point)

            self.client.simPlotLineStrip(
                lane_points,
                color_rgba=lane_color,
                thickness=2.0,
                duration=-1.0,
                is_persistent=True,
            )

        self.client.simPlotPoints(
            station_points,
            color_rgba=[1.0, 1.0, 1.0, 0.75],
            size=8.0,
            duration=-1.0,
            is_persistent=True,
        )

        if hasattr(self.client, "simPlotStrings"):
            first_x, first_y, _ = self.grid_to_world(0, 0)
            self.client.simPlotStrings(
                [
                    "WHITE = UNVISITED | GREEN = COMPLETED | "
                    "PURPLE = COMPLETED BY HELPER"
                ],
                [
                    airsim.Vector3r(
                        first_x,
                        first_y - max(2.0, self.column_spacing * 0.75),
                        self.grid_ground_z(0, 0) - 1.0,
                    )
                ],
                scale=1.25,
                color_rgba=[1.0, 1.0, 1.0, 1.0],
                duration=-1.0,
            )

    def show_cell_actions(
            self,
            completed_moves,
            duration=2.5,
            action_durations=None,
    ):
        """Show the active job at each drone while it dwells over a crop."""
        if not self.presentation_mode or not completed_moves:
            return

        colors = {
            "inspection": [0.20, 1.0, 0.30, 1.0],
            "watering": [0.15, 0.50, 1.0, 1.0],
            "planting": [1.0, 0.60, 0.10, 1.0],
        }

        try:
            for task_type, color in colors.items():
                display_duration = (
                    float(action_durations.get(task_type, duration))
                    if action_durations is not None
                    else duration
                )
                matching = [
                    move for move in completed_moves
                    if move[3] == task_type
                ]
                if not matching:
                    continue

                marker_points = []
                label_points = []
                guide_lines = []
                labels = []
                for drone, row, col, _ in matching:
                    world_x, world_y, world_z = self.grid_to_world(row, col)
                    vehicle_name = self.get_vehicle_name(drone.drone_id)
                    actual_x, actual_y, actual_z = self._get_world_position(
                        vehicle_name
                    )
                    marker_points.append(
                        airsim.Vector3r(world_x, world_y, world_z)
                    )
                    label_points.append(
                        airsim.Vector3r(
                            actual_x,
                            actual_y,
                            actual_z - 1.0,
                        )
                    )
                    guide_lines.append(
                        (
                            airsim.Vector3r(
                                world_x,
                                world_y,
                                self.grid_ground_z(row, col),
                            ),
                            airsim.Vector3r(
                                actual_x,
                                actual_y,
                                actual_z,
                            ),
                        )
                    )
                    labels.append(
                        f"D{drone.drone_id + 1} "
                        f"{'HELPER ' if drone.helper_mode else ''}"
                        f"{task_type.upper()} {display_duration:g}s "
                        f"R{row + 1} S{col + 1}"
                    )

                self.client.simPlotPoints(
                    marker_points,
                    color_rgba=color,
                    size=28.0,
                    duration=display_duration,
                    is_persistent=False,
                )
                # Connect each true crop center to the UAV's measured rendered
                # pose. A centered UAV produces a vertical line; any remaining
                # horizontal error is shown directly as a slanted line.
                for ground_point, drone_point in guide_lines:
                    self.client.simPlotLineStrip(
                        [ground_point, drone_point],
                        color_rgba=color,
                        thickness=4.0,
                        duration=display_duration,
                        is_persistent=False,
                    )
                self.client.simPlotStrings(
                    labels,
                    label_points,
                    scale=1.4,
                    color_rgba=color,
                    duration=display_duration,
                )
        except Exception as error:
            print(f"Task-marker warning: {error}")

    def show_workload_transfer(self, event, duration=6.0):
        """Announce safe opposite-end LP assistance above the helper UAV."""
        if not self.presentation_mode:
            return

        try:
            helper_id = event["helper_drone_id"]
            donor_id = event["donor_drone_id"]
            lane = event["lane"]
            cell_count = event["cell_count"]
            entry_station = event.get("entry_station")
            vehicle_name = self.get_vehicle_name(helper_id)
            actual_x, actual_y, actual_z = self._get_world_position(
                vehicle_name
            )
            self.client.simPlotStrings(
                [
                    f"D{helper_id + 1} HELPING D{donor_id + 1} | "
                    f"ROW {lane + 1}"
                    + (
                        f" FROM S{entry_station}"
                        if entry_station is not None
                        else ""
                    )
                    + f" | {cell_count} REMAINING"
                ],
                [
                    airsim.Vector3r(
                        actual_x,
                        actual_y,
                        actual_z - 2.0,
                    )
                ],
                scale=1.5,
                color_rgba=[0.75, 0.25, 1.0, 1.0],
                duration=duration,
            )
        except Exception as error:
            print(f"Workload-transfer marker warning: {error}")

    def show_cell_completed(
            self,
            drone,
            row,
            col,
            action,
            helper_mode=False,
    ):
        """Replace an unvisited station with a persistent completion marker."""
        if not self.presentation_mode:
            return

        color = (
            [0.75, 0.25, 1.0, 1.0]
            if helper_mode
            else [0.15, 1.0, 0.35, 1.0]
        )
        try:
            world_x, world_y, _ = self.grid_to_world(row, col)
            point = airsim.Vector3r(
                world_x,
                world_y,
                self.grid_ground_z(row, col) - 0.08,
            )
            self.client.simPlotPoints(
                [point],
                color_rgba=color,
                size=18.0,
                duration=-1.0,
                is_persistent=True,
            )
            if helper_mode:
                self.client.simPlotStrings(
                    [
                        f"D{drone.drone_id + 1} HELPER COMPLETED "
                        f"{action.upper()} R{row + 1} S{col + 1}"
                    ],
                    [
                        airsim.Vector3r(
                            world_x,
                            world_y,
                            self.grid_ground_z(row, col) - 1.0,
                        )
                    ],
                    scale=1.15,
                    color_rgba=color,
                    duration=5.0,
                )
        except Exception as error:
            print(f"Completion-marker warning: {error}")

    def show_workload_waiting(self, drone, duration=120.0):
        """Show that a PCP UAV has finished its fixed assignment."""
        if not self.presentation_mode:
            return

        try:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            actual_x, actual_y, actual_z = self._get_world_position(
                vehicle_name
            )
            self.client.simPlotStrings(
                [
                    f"D{drone.drone_id + 1} FINISHED ASSIGNED WORK | "
                    "WAITING"
                ],
                [
                    airsim.Vector3r(
                        actual_x,
                        actual_y,
                        actual_z - 2.0,
                    )
                ],
                scale=1.5,
                color_rgba=[1.0, 1.0, 1.0, 1.0],
                duration=duration,
            )
        except Exception as error:
            print(f"Workload-waiting marker warning: {error}")

    def show_safety_waiting(self, drone, duration=2.0):
        """Briefly identify a temporary physical-separation hold."""
        if not self.presentation_mode:
            return

        try:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            actual_x, actual_y, actual_z = self._get_world_position(
                vehicle_name
            )
            self.client.simPlotStrings(
                [
                    f"D{drone.drone_id + 1} SAFETY HOLD | "
                    "WAITING FOR CLEARANCE"
                ],
                [
                    airsim.Vector3r(
                        actual_x,
                        actual_y,
                        actual_z - 2.0,
                    )
                ],
                scale=1.2,
                color_rgba=[0.25, 0.75, 1.0, 1.0],
                duration=duration,
            )
        except Exception as error:
            print(f"Safety-hold marker warning: {error}")

    def get_vehicle_name(self, drone_id=0):
        """Map a logical drone ID to its AirSim vehicle name."""
        if not self.vehicles:
            self.connect()

        if drone_id < 0 or drone_id >= len(self.vehicles):
            raise ValueError(
                f"Drone ID {drone_id} was requested, but only "
                f"{len(self.vehicles)} configured vehicle(s) are available: "
                f"{self.vehicles}"
            )

        return self.vehicles[drone_id]

    def enable_vehicle(self, drone_id=0):
        """Enable API control and arm one vehicle."""
        vehicle_name = self.get_vehicle_name(drone_id)

        self.client.enableApiControl(
            True,
            vehicle_name=vehicle_name
        )
        self.client.armDisarm(
            True,
            vehicle_name=vehicle_name
        )

        print(f"{vehicle_name} is armed and under API control.")

    def takeoff(self, drone_id=0):
        """Take off one vehicle."""
        vehicle_name = self.get_vehicle_name(drone_id)

        print(f"{vehicle_name} is taking off...")

        self.client.takeoffAsync(
            vehicle_name=vehicle_name
        ).join()

        print(f"{vehicle_name} completed takeoff.")

    def land(self, drone_id=0):
        """Land one vehicle."""
        vehicle_name = self.get_vehicle_name(drone_id)

        print(f"{vehicle_name} is landing...")

        self.client.landAsync(
            vehicle_name=vehicle_name
        ).join()

        print(f"{vehicle_name} landed.")

    def grid_to_world(self, row, col):
        """Convert a logical grid cell into common world coordinates."""
        saved_point = self.saved_scan_points.get((row, col))
        if saved_point is None:
            world_x = row * self.row_spacing
            world_y = self.scan_start_y + col * self.column_spacing
        else:
            world_x, world_y = saved_point
        world_z = self.altitude

        return world_x, world_y, world_z

    def grid_ground_z(self, row, col):
        """Return the saved crop-surface elevation for a grid station."""
        return self.saved_scan_ground_z.get((row, col), 0.0)

    def world_to_vehicle_local(
            self,
            vehicle_name,
            world_x,
            world_y
    ):
        """Convert common world coordinates to a vehicle-local target."""
        spawn_offset = self.spawn_offsets.get(
            vehicle_name,
            (0, 0)
        )

        spawn_x = spawn_offset[0]
        spawn_y = spawn_offset[1]

        local_x = world_x - spawn_x
        local_y = world_y - spawn_y

        return local_x, local_y

    def grid_to_airsim(self, row, col, drone_id=0):
        """Convert a common grid cell into a vehicle-local AirSim target."""
        vehicle_name = self.get_vehicle_name(drone_id)

        world_x, world_y, world_z = self.grid_to_world(row, col)

        local_x, local_y = self.world_to_vehicle_local(
            vehicle_name,
            world_x,
            world_y
        )

        return local_x, local_y, world_z

    def move_to_cell(self, row, col, drone_id=0):
        """Move one AirSim vehicle to a logical farm-grid cell."""
        vehicle_name = self.get_vehicle_name(drone_id)

        x, y, z = self.grid_to_airsim(
            row,
            col,
            drone_id
        )

        world_x, world_y, world_z = self.grid_to_world(row, col)

        print(
            f"Moving {vehicle_name} to grid cell ({row}, {col}) | "
            f"world target ({world_x}, {world_y}, {world_z}) | "
            f"local command ({x}, {y}, {z})"
        )

        self.client.moveToPositionAsync(
            x,
            y,
            z,
            self.velocity,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(
                is_rate=False,
                yaw_or_rate=self.row_yaw_degrees
            ),
            vehicle_name=vehicle_name
        ).join()

        print(f"{vehicle_name} reached grid cell ({row}, {col}).")

    def release_vehicle(self, drone_id=0):
        """Disarm one vehicle and release API control."""
        vehicle_name = self.get_vehicle_name(drone_id)

        self.client.armDisarm(
            False,
            vehicle_name=vehicle_name
        )
        self.client.enableApiControl(
            False,
            vehicle_name=vehicle_name
        )

        print(f"API control released for {vehicle_name}.")

    def safe_shutdown(self, drone_id=0):
        """Lower one vehicle onto its spawn pad, then release it."""
        vehicle_name = self.get_vehicle_name(drone_id)
        try:
            self.client.moveToPositionAsync(
                0,
                0,
                -0.35,
                0.75,
                timeout_sec=10,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=airsim.YawMode(
                    is_rate=False,
                    yaw_or_rate=self.row_yaw_degrees
                ),
                vehicle_name=vehicle_name
            ).join()
        except Exception as error:
            print(f"Controlled-descent warning for {vehicle_name}: {error}")
        finally:
            self.release_vehicle(drone_id)

    def enable_drones(self, drones):
        """Arm and take off all logical drones."""
        if not self.vehicles:
            self.connect()

        if len(drones) > len(self.vehicles):
            raise ValueError(
                f"The mission requires {len(drones)} drones, but only "
                f"{len(self.vehicles)} AirSim vehicles are available."
            )

        print("Enabling and arming all drones...")

        enabled_ids = []

        try:
            for drone in drones:
                self.enable_vehicle(drone.drone_id)
                enabled_ids.append(drone.drone_id)

            print("Taking off all drones...")

            takeoffs = []

            for drone in drones:
                vehicle_name = self.get_vehicle_name(drone.drone_id)

                takeoffs.append(
                    self.client.takeoffAsync(
                        vehicle_name=vehicle_name
                    )
                )

            for command in takeoffs:
                command.join()

            print("All drones completed takeoff.")
            self._initialize_telemetry(drones)

        except Exception:
            for drone_id in enabled_ids:
                try:
                    self.release_vehicle(drone_id)
                except Exception:
                    pass

            raise

    def move_drone_to_cell(self, drone, row, col):
        """Compatibility method used by run_experiments.py."""
        self.move_to_cell(
            row=row,
            col=col,
            drone_id=drone.drone_id
        )

    def move_drones_to_cells(
            self,
            planned_moves,
            row_transfer_barrier=None,
    ):
        """Dispatch one movement command per UAV and wait for the round."""
        targets = []

        for drone, row, col in planned_moves:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            local_x, local_y, local_z = self.grid_to_airsim(
                row,
                col,
                drone.drone_id
            )
            world_x, world_y, world_z = self.grid_to_world(row, col)

            print(
                f"Dispatching {vehicle_name}: grid ({row}, {col}) | "
                f"world ({world_x}, {world_y}, {world_z}) | "
                f"local ({local_x}, {local_y}, {local_z})"
            )

            targets.append({
                "drone": drone,
                "row": row,
                "col": col,
                "vehicle_name": vehicle_name,
                "local_x": local_x,
                "local_y": local_y,
                "local_z": local_z,
                "changes_row": row != drone.x,
            })

        transfer_targets = [
            target
            for target in targets
            if target["changes_row"]
            and self.row_transfer_altitude is not None
        ]

        if transfer_targets:
            # Give each simultaneously transferring UAV its own protected
            # altitude.  This keeps it separated both from UAVs scanning at
            # crop height and from another UAV that may also cross rows.
            transfer_altitudes = {}
            climb_commands = []
            for transfer_index, target in enumerate(
                    sorted(
                        transfer_targets,
                        key=lambda item: item["drone"].drone_id,
                    )
            ):
                vehicle_name = target["vehicle_name"]
                current_x, current_y, _ = self._get_position(vehicle_name)
                transfer_altitude = (
                    self.row_transfer_altitude
                    - transfer_index * self.row_transfer_vertical_spacing
                )
                transfer_altitudes[vehicle_name] = transfer_altitude
                print(
                    f"Safe row transfer: {vehicle_name} climbing to "
                    f"{abs(transfer_altitude):g} m before crossing from "
                    f"row {target['drone'].x + 1} to row "
                    f"{target['row'] + 1}."
                )
                climb_commands.append(
                    self.client.moveToPositionAsync(
                        current_x,
                        current_y,
                        transfer_altitude,
                        self.velocity,
                        drivetrain=(
                            airsim.DrivetrainType.MaxDegreeOfFreedom
                        ),
                        yaw_mode=airsim.YawMode(
                            is_rate=False,
                            yaw_or_rate=self.row_yaw_degrees,
                        ),
                        vehicle_name=vehicle_name,
                    )
                )

            for command in climb_commands:
                command.join()

            if row_transfer_barrier is not None:
                print(
                    "Synchronized row transfer: protected climb complete; "
                    "waiting for the transfer group before crossing."
                )
                try:
                    row_transfer_barrier.wait(timeout=60.0)
                except threading.BrokenBarrierError as error:
                    raise RuntimeError(
                        "The synchronized row-transfer group could not "
                        "complete its climb phase."
                    ) from error

            crossing_commands = []
            for target in targets:
                vehicle_name = target["vehicle_name"]
                crossing_z = transfer_altitudes.get(
                    vehicle_name,
                    target["local_z"],
                )
                crossing_commands.append(
                    self.client.moveToPositionAsync(
                        target["local_x"],
                        target["local_y"],
                        crossing_z,
                        self.velocity,
                        drivetrain=(
                            airsim.DrivetrainType.MaxDegreeOfFreedom
                        ),
                        yaw_mode=airsim.YawMode(
                            is_rate=False,
                            yaw_or_rate=self.row_yaw_degrees,
                        ),
                        vehicle_name=vehicle_name,
                    )
                )

            for command in crossing_commands:
                command.join()

            if row_transfer_barrier is not None:
                print(
                    "Synchronized row transfer: protected crossing "
                    "complete; waiting for the transfer group before "
                    "descending."
                )
                try:
                    row_transfer_barrier.wait(timeout=60.0)
                except threading.BrokenBarrierError as error:
                    raise RuntimeError(
                        "The synchronized row-transfer group could not "
                        "complete its crossing phase."
                    ) from error

            descent_commands = []
            for target in transfer_targets:
                vehicle_name = target["vehicle_name"]
                print(
                    f"Safe row transfer: {vehicle_name} reached row "
                    f"{target['row'] + 1}; descending to the "
                    "crop-scanning altitude."
                )
                descent_commands.append(
                    self.client.moveToPositionAsync(
                        target["local_x"],
                        target["local_y"],
                        target["local_z"],
                        self.velocity,
                        drivetrain=(
                            airsim.DrivetrainType.MaxDegreeOfFreedom
                        ),
                        yaw_mode=airsim.YawMode(
                            is_rate=False,
                            yaw_or_rate=self.row_yaw_degrees,
                        ),
                        vehicle_name=vehicle_name,
                    )
                )

            for command in descent_commands:
                command.join()
        else:
            commands = []
            for target in targets:
                commands.append(
                    self.client.moveToPositionAsync(
                        target["local_x"],
                        target["local_y"],
                        target["local_z"],
                        self.velocity,
                        drivetrain=(
                            airsim.DrivetrainType.MaxDegreeOfFreedom
                        ),
                        yaw_mode=airsim.YawMode(
                            is_rate=False,
                            yaw_or_rate=self.row_yaw_degrees,
                        ),
                        vehicle_name=target["vehicle_name"],
                    )
                )

            for command in commands:
                command.join()

        self._settle_drones_at_cells(planned_moves)

        for target in targets:
            print(
                f"{target['vehicle_name']} centered over its assigned "
                "crop station."
            )

        self._record_round_telemetry(planned_moves)
        print("All UAVs completed the movement round.")

    def hold_failed_drone(self, drone, separation_m=3):
        """Apply the configured physical behavior to a logically failed UAV."""
        if self.failed_uav_behavior == "controlled_descent":
            return self.controlled_descent_failed_drone(drone)

        vehicle_name = self.get_vehicle_name(drone.drone_id)
        current_x, current_y, _ = self._get_position(vehicle_name)
        hold_altitude = self.altitude - abs(separation_m)

        print(
            f"Safety controller moving {vehicle_name} to a "
            f"{abs(hold_altitude):g} m hold altitude..."
        )
        self.client.moveToPositionAsync(
            current_x,
            current_y,
            hold_altitude,
            1,
            timeout_sec=15,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(
                is_rate=False,
                yaw_or_rate=self.row_yaw_degrees
            ),
            vehicle_name=vehicle_name
        ).join()

        self._record_round_telemetry([(drone, drone.x, drone.y)])
        print(
            f"{vehicle_name} is holding safely and will receive no more "
            "coverage commands."
        )
        self.failed_vehicle_outcomes[vehicle_name] = {
            "behavior": "hold",
            "grounded": False,
            "disarmed": False,
            "api_released": False,
        }
        return True

    def controlled_descent_failed_drone(self, drone):
        """Lower, disarm, and release a failed UAV at its failure location."""
        vehicle_name = self.get_vehicle_name(drone.drone_id)
        current_x, current_y, _ = self._get_position(vehicle_name)

        print(
            f"Failure response: lowering {vehicle_name} at its current "
            "field position, then disarming it..."
        )
        self.client.moveToPositionAsync(
            current_x,
            current_y,
            self.failed_uav_ground_z,
            self.failed_uav_descent_velocity,
            timeout_sec=20,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(
                is_rate=False,
                yaw_or_rate=self.row_yaw_degrees,
            ),
            vehicle_name=vehicle_name,
        ).join()

        self._record_round_telemetry([(drone, drone.x, drone.y)])
        self.client.armDisarm(False, vehicle_name=vehicle_name)
        self.client.enableApiControl(False, vehicle_name=vehicle_name)
        self.grounded_failed_vehicles.add(vehicle_name)
        self.failed_vehicle_outcomes[vehicle_name] = {
            "behavior": "controlled_descent",
            "grounded": True,
            "disarmed": True,
            "api_released": True,
        }
        self._mark_camera_preview_failed(vehicle_name)
        print(
            f"{vehicle_name} completed its controlled field descent and "
            "was disarmed. Active UAVs will continue the mission."
        )
        return True

    def capture_crop_images(self, planned_moves):
        """Capture, classify, and select the action for each assigned UAV.

        A ``None`` task requests a camera-driven decision.  An explicit task
        is retained for backward compatibility with older callers.
        """
        self.scan_directory.mkdir(parents=True, exist_ok=True)
        records = []
        pose_records = []
        perception_records = []
        decisions = []

        for drone, row, col, task_type in planned_moves:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            actual_x, actual_y, actual_z = self._get_world_position(
                vehicle_name
            )
            target_x, target_y, target_z = self.grid_to_world(row, col)
            capture_error = math.hypot(
                actual_x - target_x,
                actual_y - target_y,
            )
            vertical_capture_error = abs(actual_z - target_z)
            if capture_error > self.arrival_tolerance_m:
                raise RuntimeError(
                    f"{vehicle_name} drifted {capture_error:.2f} m from "
                    f"crop station R{row + 1} S{col + 1} before image "
                    "capture; the scan was cancelled."
                )
            captured_at = datetime.now(timezone.utc)
            timestamp = captured_at.strftime("%Y%m%dT%H%M%S_%fZ")
            filename = (
                f"{vehicle_name}_row{row}_col{col}_{timestamp}.png"
            )
            image_path = self.scan_directory / filename

            responses = self.client.simGetImages(
                [
                    airsim.ImageRequest(
                        "bottom_center",
                        airsim.ImageType.Scene,
                        pixels_as_float=False,
                        compress=True
                    )
                ],
                vehicle_name=vehicle_name
            )

            if not responses or not responses[0].image_data_uint8:
                raise RuntimeError(
                    f"No bottom-camera image was returned for {vehicle_name}."
                )

            response = responses[0]
            image_data = bytes(response.image_data_uint8)
            image_path.write_bytes(image_data)
            world_x, world_y, world_z = self.grid_to_world(row, col)

            analysis = self.crop_analyzer.analyze_bytes(image_data)
            if task_type is None:
                task_type = analysis["recommended_task"]

            record = {
                "mission_id": self.mission_id,
                "timestamp_utc": captured_at.isoformat(),
                "vehicle": vehicle_name,
                "drone_id": drone.drone_id,
                "row": row,
                "column": col,
                "task_type": task_type,
                "world_x_m": world_x,
                "world_y_m": world_y,
                "altitude_ned_m": world_z,
                "image_width": response.width,
                "image_height": response.height,
                "image_path": str(image_path.relative_to(self.project_root)),
            }
            records.append(record)
            pose_records.append({
                "mission_id": self.mission_id,
                "timestamp_utc": captured_at.isoformat(),
                "vehicle": vehicle_name,
                "drone_id": drone.drone_id,
                "row": row,
                "column": col,
                "target_world_x_m": world_x,
                "target_world_y_m": world_y,
                "target_altitude_ned_m": world_z,
                "actual_world_x_m": actual_x,
                "actual_world_y_m": actual_y,
                "actual_altitude_ned_m": actual_z,
                "horizontal_alignment_error_m": capture_error,
                "vertical_alignment_error_m": vertical_capture_error,
            })
            self.images_captured += 1

            perception_record = {
                "mission_id": self.mission_id,
                "timestamp_utc": captured_at.isoformat(),
                "vehicle": vehicle_name,
                "drone_id": drone.drone_id,
                "row": row,
                "column": col,
                "assigned_task": task_type,
                "world_x_m": world_x,
                "world_y_m": world_y,
                "altitude_ned_m": world_z,
                "image_path": record["image_path"],
                **analysis,
            }
            perception_records.append(perception_record)
            self.perception_records.append(perception_record)
            decisions.append({
                "drone_id": drone.drone_id,
                "row": row,
                "column": col,
                "action": task_type,
                "analysis": analysis,
                # The main scheduler owns the Tk camera dashboard.  A
                # parallel UAV worker returns the frame so the dashboard can
                # be updated safely from the main thread.
                "vehicle_name": vehicle_name,
                "preview_image_data": image_data,
            })
            self._update_camera_preview(
                image_data,
                vehicle_name,
                row,
                col,
                task_type,
                analysis,
            )

            print(
                f"Captured crop scan: {vehicle_name} at grid "
                f"({row}, {col}) -> {record['image_path']}"
            )
            print(
                f"Local perception: {analysis['detected_crop_color']} "
                f"{analysis['detected_crop_state']} crop | "
                f"confidence {analysis['visual_confidence_percent']:.1f}% | "
                f"density {analysis['relative_density_class']} | "
                f"texture {analysis['crop_texture_percent']:.2f}% | "
                f"mission action {task_type}"
            )

        self._append_inspection_records(records)
        self._append_scan_pose_records(pose_records)
        self._append_perception_records(perception_records)
        return decisions

    def _update_camera_preview(
            self,
            image_data,
            vehicle_name,
            row,
            col,
            task_type,
            analysis,
    ):
        """Update the optional live camera dashboard without risking a run."""
        if not self.show_camera_preview or self.camera_preview_disabled:
            return
        try:
            if self.camera_preview is None:
                from Perception.camera_preview import CameraPreviewDashboard

                vehicle_names = self.vehicles or [
                    "Drone1", "Drone2", "Drone3"
                ]
                self.camera_preview = CameraPreviewDashboard(
                    vehicle_names,
                    topmost=self.camera_preview_topmost,
                )
                print(
                    "Live downward-camera dashboard opened for the mission."
                )
            self.camera_preview.update(
                image_data,
                vehicle_name,
                row,
                col,
                task_type,
                analysis,
            )
        except Exception as error:
            self.camera_preview_disabled = True
            if self.camera_preview is not None:
                self.camera_preview.close()
                self.camera_preview = None
            print(
                "Camera-preview warning: the live dashboard was disabled "
                f"without stopping the mission ({error})."
            )

    def _close_camera_preview(self):
        if self.camera_preview is not None:
            self.camera_preview.close()
            self.camera_preview = None

    def _mark_camera_preview_failed(self, vehicle_name):
        if self.camera_preview is None or self.camera_preview_disabled:
            return
        try:
            self.camera_preview.mark_failed(vehicle_name)
        except Exception as error:
            print(f"Camera-preview status warning: {error}")

    def _append_inspection_records(self, records):
        """Append captured-image metadata to the mission inspection log."""
        if not records:
            return

        with self._file_write_lock:
            self.inspection_log_path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not self.inspection_log_path.exists()

            with self.inspection_log_path.open("a", newline="") as log_file:
                writer = csv.DictWriter(
                    log_file,
                    fieldnames=records[0].keys(),
                )
                if write_header:
                    writer.writeheader()
                writer.writerows(records)

    def _append_scan_pose_records(self, records):
        """Append exact target and rendered UAV poses for every scan."""
        if not records:
            return

        with self._file_write_lock:
            self.scan_pose_log_path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not self.scan_pose_log_path.exists()

            with self.scan_pose_log_path.open("a", newline="") as log_file:
                writer = csv.DictWriter(
                    log_file,
                    fieldnames=records[0].keys(),
                )
                if write_header:
                    writer.writeheader()
                writer.writerows(records)

    def _append_perception_records(self, records):
        """Append perception results to master and per-mission CSV logs."""
        if not records:
            return

        with self._file_write_lock:
            for output_path in (
                self.perception_log_path,
                self.mission_perception_log_path,
            ):
                output_path.parent.mkdir(parents=True, exist_ok=True)
                write_header = (
                    not output_path.exists()
                    or output_path.stat().st_size == 0
                )

                with output_path.open("a", newline="") as log_file:
                    writer = csv.DictWriter(
                        log_file,
                        fieldnames=records[0].keys(),
                    )
                    if write_header:
                        writer.writeheader()
                    writer.writerows(records)

    def _get_position(self, vehicle_name):
        state = self.client.getMultirotorState(vehicle_name=vehicle_name)
        position = state.kinematics_estimated.position
        return position.x_val, position.y_val, position.z_val

    def _get_world_position(self, vehicle_name):
        """Read the rendered UAV pose in the same world frame as crops."""
        try:
            pose = self.client.simGetObjectPose(vehicle_name)
            position = pose.position
            values = (
                float(position.x_val),
                float(position.y_val),
                float(position.z_val),
            )
            if all(math.isfinite(value) for value in values):
                return values
        except Exception:
            pass

        # Lightweight test clients and older AirSim builds may not expose the
        # rendered actor pose. Convert vehicle-local telemetry as a fallback.
        local_x, local_y, local_z = self._get_position(vehicle_name)
        spawn_x, spawn_y, _ = self.spawn_offsets.get(
            vehicle_name,
            (0.0, 0.0, 0.0),
        )
        return local_x + spawn_x, local_y + spawn_y, local_z

    def _wait_for_vehicles_to_settle(
            self,
            vehicle_names,
            timeout_seconds=4.0,
            speed_tolerance=0.08,
    ):
        """Wait for three consecutive low-speed samples after braking."""
        deadline = time.monotonic() + timeout_seconds
        stable_samples = 0

        while time.monotonic() < deadline:
            try:
                speeds = []
                for vehicle_name in vehicle_names:
                    state = self.client.getMultirotorState(
                        vehicle_name=vehicle_name
                    )
                    velocity = state.kinematics_estimated.linear_velocity
                    speeds.append(
                        math.sqrt(
                            velocity.x_val ** 2
                            + velocity.y_val ** 2
                            + velocity.z_val ** 2
                        )
                    )
            except Exception:
                # Test doubles and older clients may not expose velocity.
                return

            if speeds and max(speeds) <= speed_tolerance:
                stable_samples += 1
                if stable_samples >= 3:
                    return
            else:
                stable_samples = 0
            time.sleep(0.10)

        print(
            "Settle warning: continuing with rendered-pose verification "
            "after the braking timeout."
        )

    def _hover_vehicles(self, vehicle_names):
        """Brake the requested UAVs and wait until their hover commands end."""
        commands = [
            self.client.hoverAsync(vehicle_name=vehicle_name)
            for vehicle_name in vehicle_names
        ]
        for command in commands:
            command.join()

    def _settle_drones_at_cells(self, planned_moves):
        """Fine-center each rendered UAV over its crop after it has stopped."""
        targets = []
        for drone, row, col in planned_moves:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            target = self.grid_to_world(row, col)
            targets.append((vehicle_name, row, col, target))

        if not targets:
            return

        vehicle_names = [target[0] for target in targets]
        # moveToPositionAsync can finish while the vehicle is still braking
        # inside AirSim's broad arrival radius. Hover first, then measure the
        # stationary position before deciding whether correction is needed.
        self._hover_vehicles(vehicle_names)
        self._wait_for_vehicles_to_settle(vehicle_names)

        final_errors = {}
        outlying = []
        for attempt in range(self.alignment_correction_attempts + 1):
            final_errors = {}
            outlying = []

            for vehicle_name, row, col, target in targets:
                current_x, current_y, current_z = self._get_world_position(
                    vehicle_name
                )
                target_x, target_y, target_z = target
                horizontal_error = math.hypot(
                    current_x - target_x,
                    current_y - target_y,
                )
                final_errors[vehicle_name] = horizontal_error

                if horizontal_error > self.arrival_tolerance_m:
                    outlying.append(
                        (
                            vehicle_name,
                            row,
                            col,
                            target,
                            (current_x, current_y, current_z),
                            horizontal_error,
                        )
                    )

            if not outlying or attempt == self.alignment_correction_attempts:
                break

            print(
                f"Fine-centering {len(outlying)} UAV(s) before scanning "
                f"(correction {attempt + 1}/"
                f"{self.alignment_correction_attempts}; maximum error "
                f"{max(final_errors.values()):.2f} m)..."
            )
            correction_commands = []
            for (
                vehicle_name,
                _,
                _,
                target,
                current,
                distance,
            ) in outlying:
                target_x, target_y, target_z = target
                current_x, current_y, current_z = current

                # Short moveToPosition commands are ignored inside
                # Cosys-AirSim's roughly 0.30 m acceptance zone. Apply the
                # measured remaining displacement as a one-second velocity
                # command instead; this bypasses the position arrival radius.
                correction_duration = 1.0
                velocity_scale = min(
                    (
                        self.alignment_proportional_gain
                        / correction_duration
                    ),
                    self.alignment_velocity / distance,
                )
                command = self.client.moveByVelocityAsync(
                    (target_x - current_x) * velocity_scale,
                    (target_y - current_y) * velocity_scale,
                    0.0,
                    correction_duration,
                    drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                    yaw_mode=airsim.YawMode(
                        is_rate=False,
                        yaw_or_rate=self.row_yaw_degrees,
                    ),
                    vehicle_name=vehicle_name,
                )
                correction_commands.append(command)

            for command in correction_commands:
                command.join()
            self._hover_vehicles(
                [vehicle_name for vehicle_name, *_ in outlying]
            )
            self._wait_for_vehicles_to_settle(
                [vehicle_name for vehicle_name, *_ in outlying]
            )

        if outlying:
            details = ", ".join(
                f"{vehicle_name} at R{row + 1} S{col + 1}: "
                f"{final_errors[vehicle_name]:.2f} m horizontal error"
                for vehicle_name, row, col, _, _, _ in outlying
            )
            raise RuntimeError(
                "Crop-station alignment could not be verified within "
                f"{self.arrival_tolerance_m:.2f} m ({details})."
            )

        self.last_cell_alignment_errors = final_errors
        maximum_error = max(final_errors.values(), default=0.0)
        print(
            "Crop-station alignment verified; maximum horizontal error "
            f"{maximum_error:.2f} m."
        )

    def _initialize_telemetry(self, drones):
        """Capture post-takeoff baselines, excluding launch-pad contact."""
        for drone in drones:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            self.last_positions[vehicle_name] = self._get_position(vehicle_name)
            self.physical_distance_m[vehicle_name] = 0.0
            self.collision_counts[vehicle_name] = 0

            collision = self.client.simGetCollisionInfo(vehicle_name=vehicle_name)
            self.last_collision_timestamps[vehicle_name] = (
                collision.time_stamp if collision.has_collided else None
            )

    def _record_round_telemetry(self, planned_moves):
        """Accumulate physical distance and new AirSim collision events."""
        for drone, _, _ in planned_moves:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            current = self._get_position(vehicle_name)
            previous = self.last_positions.get(vehicle_name, current)
            distance = sum(
                (current[index] - previous[index]) ** 2
                for index in range(3)
            ) ** 0.5

            self.physical_distance_m[vehicle_name] = (
                self.physical_distance_m.get(vehicle_name, 0.0) + distance
            )
            self.last_positions[vehicle_name] = current

            collision = self.client.simGetCollisionInfo(vehicle_name=vehicle_name)
            timestamp = collision.time_stamp if collision.has_collided else None
            previous_timestamp = self.last_collision_timestamps.get(vehicle_name)

            if timestamp is not None and timestamp != previous_timestamp:
                self.collision_counts[vehicle_name] = (
                    self.collision_counts.get(vehicle_name, 0) + 1
                )
                print(
                    f"AirSim collision detected for {vehicle_name}: "
                    f"{collision.object_name}"
                )

            self.last_collision_timestamps[vehicle_name] = timestamp

    def get_airsim_metrics(self):
        texture_scores = [
            record["crop_texture_percent"]
            for record in self.perception_records
        ]
        density_counts = {
            density: sum(
                record["relative_density_class"] == density
                for record in self.perception_records
            )
            for density in ("sparse", "moderate", "dense")
        }
        failed_outcomes = list(self.failed_vehicle_outcomes.values())
        return {
            "physical_distance_m": sum(self.physical_distance_m.values()),
            "airsim_collisions": sum(self.collision_counts.values()),
            "images_captured": self.images_captured,
            "camera_controlled_actions": len(self.perception_records),
            "camera_action_mismatches": sum(
                record["assigned_task"] != record["recommended_task"]
                for record in self.perception_records
            ),
            "mean_crop_texture_percent": (
                sum(texture_scores) / len(texture_scores)
                if texture_scores else 0.0
            ),
            "perceived_sparse_cells": density_counts["sparse"],
            "perceived_moderate_cells": density_counts["moderate"],
            "perceived_dense_cells": density_counts["dense"],
            "landing_completed": self.landing_completed,
            "failed_uav_behavior": (
                failed_outcomes[-1]["behavior"]
                if failed_outcomes else None
            ),
            "failed_uav_grounded": any(
                outcome["grounded"] for outcome in failed_outcomes
            ),
        }

    def return_drones_home(self, drones):
        """Return all UAVs to verified positions above their launch pads."""
        return_altitude = self.altitude - 3
        return_speed = max(self.velocity, 2)

        print(
            f"Climbing all drones to the {abs(return_altitude):g} m "
            "return altitude..."
        )
        climb_commands = []

        for drone in drones:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            current_x, current_y, _ = self._get_position(vehicle_name)
            climb_commands.append(
                self.client.moveToPositionAsync(
                    current_x,
                    current_y,
                    return_altitude,
                    return_speed,
                    timeout_sec=10,
                    drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                    yaw_mode=airsim.YawMode(
                        is_rate=False,
                        yaw_or_rate=self.row_yaw_degrees
                    ),
                    vehicle_name=vehicle_name
                )
            )

        for command in climb_commands:
            command.join()

        print("Returning all drones to the launch pad...")
        return_commands = []

        for drone in drones:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            current_x, current_y, current_z = self._get_position(vehicle_name)
            distance_home = (
                current_x ** 2
                + current_y ** 2
                + (current_z - return_altitude) ** 2
            ) ** 0.5
            timeout = max(30, distance_home / return_speed * 1.5 + 10)
            command = self.client.moveToPositionAsync(
                0,
                0,
                return_altitude,
                return_speed,
                timeout_sec=timeout,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=airsim.YawMode(
                    is_rate=False,
                    yaw_or_rate=self.row_yaw_degrees
                ),
                vehicle_name=vehicle_name
            )
            return_commands.append((vehicle_name, command))

        for vehicle_name, command in return_commands:
            command.join()

        # A long return flight can stop just outside the strict pad tolerance.
        # Retry only the outlying UAV after the concurrent return commands have
        # finished, avoiding an unnecessary abort while preserving a safe check.
        for drone in drones:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            current_x, current_y, _ = self._get_position(vehicle_name)
            horizontal_error = (current_x ** 2 + current_y ** 2) ** 0.5

            for attempt in range(1, 3):
                if horizontal_error <= 0.75:
                    break
                print(
                    f"{vehicle_name} is {horizontal_error:.2f} m from its "
                    f"launch position; applying correction {attempt}/2."
                )
                self.client.moveToPositionAsync(
                    0,
                    0,
                    return_altitude,
                    0.75,
                    timeout_sec=15,
                    drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                    yaw_mode=airsim.YawMode(
                        is_rate=False,
                        yaw_or_rate=self.row_yaw_degrees
                    ),
                    vehicle_name=vehicle_name
                ).join()
                current_x, current_y, _ = self._get_position(vehicle_name)
                horizontal_error = (current_x ** 2 + current_y ** 2) ** 0.5

            if horizontal_error > 1:
                raise RuntimeError(
                    f"{vehicle_name} is still {horizontal_error:.2f} m from "
                    "its launch position; landing has been stopped."
                )
            print(
                f"{vehicle_name} verified above its launch pad "
                f"(horizontal error {horizontal_error:.2f} m)."
            )

        prelanding_commands = []
        for drone in drones:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            prelanding_commands.append(
                self.client.moveToPositionAsync(
                    0,
                    0,
                    self.altitude,
                    1,
                    timeout_sec=10,
                    drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                    yaw_mode=airsim.YawMode(
                        is_rate=False,
                        yaw_or_rate=self.row_yaw_degrees
                    ),
                    vehicle_name=vehicle_name
                )
            )

        for command in prelanding_commands:
            command.join()

        print("All drones are verified above their launch positions.")

    def close(self, drones):
        """Return every UAV and lower it onto its individual spawn pad."""
        self.landing_completed = False
        active_drones = [
            drone for drone in drones
            if self.get_vehicle_name(drone.drone_id)
            not in self.grounded_failed_vehicles
        ]
        grounded_count = len(drones) - len(active_drones)
        if grounded_count:
            print(
                f"{grounded_count} failed UAV(s) already completed a field "
                "descent and will be excluded from return-to-home commands."
            )

        if not active_drones:
            self.landing_completed = True
            print("All UAVs are already grounded and released.")
            self._close_camera_preview()
            return True

        try:
            self.return_drones_home(active_drones)
        except Exception as error:
            print(f"Return-to-home warning: {error}")
            print(
                "Landing aborted because the drones were not verified above "
                "the launch pad. They will remain hovering for safety."
            )
            self._close_camera_preview()
            return False

        # Custom mesh platforms are not always recognized as ground by
        # landAsync(). Descend concurrently to 35 cm above each spawn point,
        # then disarm so every drone settles onto the white launch pad.
        print("Descending all drones onto the launch pad...")
        descents = []

        for drone in active_drones:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            try:
                command = self.client.moveToPositionAsync(
                    0,
                    0,
                    -0.35,
                    0.75,
                    timeout_sec=10,
                    drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                    yaw_mode=airsim.YawMode(
                        is_rate=False,
                        yaw_or_rate=self.row_yaw_degrees
                    ),
                    vehicle_name=vehicle_name
                )
                descents.append((vehicle_name, command))
            except Exception as error:
                print(f"Could not start descent for {vehicle_name}: {error}")

        for vehicle_name, command in descents:
            try:
                command.join()
            except Exception as error:
                print(f"Controlled-descent warning for {vehicle_name}: {error}")

        for drone in active_drones:
            vehicle_name = self.get_vehicle_name(drone.drone_id)
            try:
                self.client.armDisarm(False, vehicle_name=vehicle_name)
            except Exception as error:
                print(f"Disarm warning for {vehicle_name}: {error}")
            finally:
                try:
                    self.client.enableApiControl(False, vehicle_name=vehicle_name)
                except Exception as error:
                    print(f"API release warning for {vehicle_name}: {error}")

        print("All active drones were lowered onto the launch pad.")
        print("All UAVs are grounded, disarmed, and released.")
        self.landing_completed = True
        self._close_camera_preview()
        return True
