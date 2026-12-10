import heapq
import random


class Grid:
    """Shared agricultural map with locally revealed crop and moisture state."""

    TASK_MODES = (
        "uniform",
        "all_watering",
        "all_planting",
        "mixed",
        "clustered",
    )
    MOVE_DURATION = 0.1
    ACTION_DURATIONS = {
        "inspection": 0.0,
        "watering": 0.4,
        "planting": 1.0,
    }
    ACTION_STATES = {
        "inspection": (1, 1),
        "watering": (1, 0),
        "planting": (0, 0),
    }

    def __init__(
            self,
            rows,
            cols,
            task_mode="mixed",
            obstacle_rate=0.0,
            seed=None,
            obstacle_sweep_axis="column"
    ):
        self.rows = rows
        self.cols = cols
        if task_mode not in self.TASK_MODES:
            raise ValueError(
                f"Unknown task mode {task_mode!r}; expected one of "
                f"{self.TASK_MODES}."
            )
        self.task_mode = task_mode
        self.obstacle_rate = obstacle_rate
        self.obstacle_sweep_axis = obstacle_sweep_axis
        self._state_random = random.Random(seed)
        self._obstacle_random = random.Random(
            None if seed is None else seed + 1_000_003
        )

        # 0 = unexplored, 1 = explored, -1 = obstacle.
        self.cells = [[0 for _ in range(cols)] for _ in range(rows)]
        self.crop_status = [[0 for _ in range(cols)] for _ in range(rows)]
        self.moisture_level = [[0 for _ in range(cols)] for _ in range(rows)]
        self.observations = {}
        self.completed_actions = {}

        self._generate_agricultural_state()
        self.generate_obstacles()

        # Compatibility view for older reports. Planners must not consult it
        # before the UAV senses the cell.
        self.tasks = self.generate_tasks()

    def _generate_agricultural_state(self):
        if self.task_mode == "clustered":
            self._generate_clustered_agricultural_state()
            return

        for row in range(self.rows):
            for col in range(self.cols):
                if self.task_mode == "uniform":
                    crop, moisture = 1, 1
                elif self.task_mode == "all_watering":
                    crop, moisture = 1, 0
                elif self.task_mode == "all_planting":
                    crop, moisture = 0, 0
                else:
                    action = self._state_random.choice(
                        ("inspection", "watering", "planting")
                    )
                    crop, moisture = {
                        "inspection": (1, 1),
                        "watering": (1, 0),
                        "planting": (0, 0),
                    }[action]

                self.crop_status[row][col] = crop
                self.moisture_level[row][col] = moisture

    def _generate_clustered_agricultural_state(self):
        """Generate spatial task patches with reproducible local similarity."""
        actions = ("inspection", "watering", "planting")
        cell_count = self.rows * self.cols
        cluster_count = min(9, max(3, cell_count // 75))
        candidates = [
            (row, col)
            for row in range(self.rows)
            for col in range(self.cols)
        ]
        centers = self._state_random.sample(candidates, cluster_count)
        center_actions = [
            actions[index % len(actions)]
            for index in range(cluster_count)
        ]
        self._state_random.shuffle(center_actions)

        for row in range(self.rows):
            for col in range(self.cols):
                nearest_index = min(
                    range(cluster_count),
                    key=lambda index: (
                        (row - centers[index][0]) ** 2
                        + (col - centers[index][1]) ** 2,
                        index,
                    ),
                )
                action = center_actions[nearest_index]

                # A small amount of local variation avoids perfectly uniform
                # artificial blocks while preserving spatial clustering.
                if self._state_random.random() < 0.05:
                    action = self._state_random.choice(actions)

                crop, moisture = {
                    "inspection": (1, 1),
                    "watering": (1, 0),
                    "planting": (0, 0),
                }[action]
                self.crop_status[row][col] = crop
                self.moisture_level[row][col] = moisture

    def generate_tasks(self):
        return [
            [self._required_action(row, col) for col in range(self.cols)]
            for row in range(self.rows)
        ]

    def generate_obstacles(self):
        obstacle_count = int(self.rows * self.cols * self.obstacle_rate)
        # Agricultural lane changes occur along the field perimeter. Keep
        # that transit corridor open so an internal obstacle never makes an
        # otherwise coverable lane permanently unreachable.
        protected_cells = {
            (row, col)
            for row in range(self.rows)
            for col in range(self.cols)
            if row in (0, self.rows - 1) or col in (0, self.cols - 1)
        }

        created = 0
        attempts = 0
        max_attempts = max(10_000, obstacle_count * 2_000)
        while created < obstacle_count:
            attempts += 1
            if attempts > max_attempts:
                raise ValueError(
                    "Could not place the requested obstacles while keeping "
                    "all coverable agricultural cells connected."
                )

            row = self._obstacle_random.randint(0, self.rows - 1)
            col = self._obstacle_random.randint(0, self.cols - 1)
            if (row, col) in protected_cells or self.cells[row][col] != 0:
                continue
            self.cells[row][col] = -1
            if self._coverable_cells_connected(self.obstacle_sweep_axis):
                created += 1
            else:
                self.cells[row][col] = 0

    def _coverable_cells_connected(self, sweep_axis):
        coverable = [
            (row, col)
            for row in range(self.rows)
            for col in range(self.cols)
            if self.cells[row][col] != -1
        ]
        if not coverable:
            return True

        visited = {coverable[0]}
        frontier = [coverable[0]]
        while frontier:
            current = frontier.pop()
            for neighbor in self.constrained_neighbors(current, sweep_axis):
                if neighbor not in visited:
                    visited.add(neighbor)
                    frontier.append(neighbor)
        return len(visited) == len(coverable)

    def _required_action(self, row, col):
        crop = self.crop_status[row][col]
        moisture = self.moisture_level[row][col]
        if crop == 1 and moisture == 0:
            return "watering"
        if crop == 0 and moisture == 0:
            return "planting"
        return "inspection"

    def sense_cell(self, row, col):
        """Reveal local state only after a UAV physically enters a cell."""
        if not self.is_valid_cell(row, col):
            raise ValueError(f"Cannot sense invalid cell ({row}, {col}).")

        observation = {
            "crop_status": self.crop_status[row][col],
            "moisture_level": self.moisture_level[row][col],
            "required_action": self._required_action(row, col),
        }
        self.cells[row][col] = 1
        self.observations[(row, col)] = observation.copy()
        return observation

    def perform_required_action(self, row, col):
        """Apply the paper's watering-before-planting action priority."""
        observation = self.sense_cell(row, col)
        action = observation["required_action"]

        self._apply_action(row, col, action)
        return action, self.ACTION_DURATIONS[action], observation

    def perform_perceived_action(self, row, col, action, perception=None):
        """Apply an action selected from a camera observation.

        The static Unreal farm encodes the pre-action agricultural state in
        the crop appearance.  Synchronize the logical cell to that observed
        state before recording the action, so mission metrics and the visual
        demonstration describe the same crop.
        """
        if not self.is_valid_cell(row, col):
            raise ValueError(f"Cannot sense invalid cell ({row}, {col}).")
        if action not in self.ACTION_DURATIONS:
            raise ValueError(f"Unknown perceived action {action!r}.")

        crop_status, moisture_level = self.ACTION_STATES[action]
        self.crop_status[row][col] = crop_status
        self.moisture_level[row][col] = moisture_level
        observation = {
            "crop_status": crop_status,
            "moisture_level": moisture_level,
            "required_action": action,
            "observation_source": "downward_camera",
        }
        if perception:
            observation.update({
                "detected_crop_color": perception.get(
                    "detected_crop_color", "unknown"
                ),
                "detected_crop_state": perception.get(
                    "detected_crop_state", "unknown"
                ),
                "visual_confidence_percent": perception.get(
                    "visual_confidence_percent", 0.0
                ),
            })

        self.cells[row][col] = 1
        self.observations[(row, col)] = observation.copy()
        # Keep the compatibility task map aligned with the camera-derived
        # ground truth even though planners never inspect it in advance.
        self.tasks[row][col] = action
        self._apply_action(row, col, action)
        return action, self.ACTION_DURATIONS[action], observation

    def _apply_action(self, row, col, action):
        """Update the agricultural state after completing one action."""

        if action == "watering":
            self.moisture_level[row][col] = 1
        elif action == "planting":
            self.crop_status[row][col] = 1

        self.completed_actions[(row, col)] = action

    def is_completed(self):
        return all(0 not in row for row in self.cells)

    def mark_visited(self, row, col):
        if self.is_valid_cell(row, col):
            self.sense_cell(row, col)

    def is_visited(self, row, col):
        return self.cells[row][col] == 1

    def is_obstacle(self, row, col):
        return self.cells[row][col] == -1

    def is_valid_cell(self, row, col):
        return (
            0 <= row < self.rows
            and 0 <= col < self.cols
            and not self.is_obstacle(row, col)
        )

    def get_task(self, row, col):
        """Compatibility accessor; planners should not call this method."""
        return self._required_action(row, col)

    def get_observation(self, row, col):
        return self.observations.get((row, col))

    def unvisited_cells(self):
        return [
            (row, col)
            for row in range(self.rows)
            for col in range(self.cols)
            if self.cells[row][col] == 0
        ]

    def unexplored_in_lane(self, lane, sweep_axis="column"):
        cells = (
            [(row, lane) for row in range(self.rows)]
            if sweep_axis == "column"
            else [(lane, col) for col in range(self.cols)]
        )
        return [
            cell for cell in cells
            if self.is_valid_cell(*cell) and not self.is_visited(*cell)
        ]

    def constrained_neighbors(self, cell, sweep_axis="column"):
        """Allow crossing crop-lane boundaries only at the lane ends."""
        row, col = cell
        for next_row, next_col in (
            (row - 1, col), (row + 1, col),
            (row, col - 1), (row, col + 1),
        ):
            if not self.is_valid_cell(next_row, next_col):
                continue
            changing_lane = (
                next_col != col if sweep_axis == "column"
                else next_row != row
            )
            at_lane_end = (
                row in (0, self.rows - 1)
                if sweep_axis == "column"
                else col in (0, self.cols - 1)
            )
            if not changing_lane or at_lane_end:
                yield next_row, next_col

    def shortest_path(self, start, goal, sweep_axis="column"):
        """A* route respecting obstacles and agricultural boundaries."""
        if start == goal:
            return [start]
        if not self.is_valid_cell(*start) or not self.is_valid_cell(*goal):
            return []

        frontier = [(0, start)]
        previous = {start: None}
        cost = {start: 0}

        while frontier:
            _, current = heapq.heappop(frontier)
            if current == goal:
                break

            for neighbor in self.constrained_neighbors(current, sweep_axis):
                new_cost = cost[current] + 1
                if neighbor not in cost or new_cost < cost[neighbor]:
                    cost[neighbor] = new_cost
                    heuristic = (
                        abs(goal[0] - neighbor[0])
                        + abs(goal[1] - neighbor[1])
                    )
                    heapq.heappush(
                        frontier, (new_cost + heuristic, neighbor)
                    )
                    previous[neighbor] = current

        if goal not in previous:
            return []

        path = []
        current = goal
        while current is not None:
            path.append(current)
            current = previous[current]
        return list(reversed(path))

    def coverage_percentage(self):
        coverable = sum(cell != -1 for row in self.cells for cell in row)
        visited = sum(cell == 1 for row in self.cells for cell in row)
        return (visited / coverable) * 100 if coverable else 0

    def obstacle_percentage(self):
        obstacles = sum(cell == -1 for row in self.cells for cell in row)
        return (obstacles / (self.rows * self.cols)) * 100
