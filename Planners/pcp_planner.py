class PCPPlanner:
    """Rigid round-robin preassigned coverage planner from the paper."""

    def __init__(self, grid, drones, sweep_axis="column"):
        if sweep_axis not in ("column", "row"):
            raise ValueError("sweep_axis must be 'column' or 'row'.")
        self.grid = grid
        self.drones = drones
        self.sweep_axis = sweep_axis

    def _cell(self, lane, position):
        return (
            (position, lane)
            if self.sweep_axis == "column"
            else (lane, position)
        )

    @property
    def lane_count(self):
        return self.grid.cols if self.sweep_axis == "column" else self.grid.rows

    @property
    def lane_length(self):
        return self.grid.rows if self.sweep_axis == "column" else self.grid.cols

    def _position_in_lane(self, cell):
        return cell[0] if self.sweep_axis == "column" else cell[1]

    def _assigned_lanes(self, drone):
        return range(drone.drone_id, self.lane_count, len(self.drones))

    def _select_lane(self, drone):
        for lane in self._assigned_lanes(drone):
            if self.grid.unexplored_in_lane(lane, self.sweep_axis):
                return lane
        return None

    def _choose_direction(self, drone, lane):
        remaining = self.grid.unexplored_in_lane(lane, self.sweep_axis)
        positions = sorted(self._position_in_lane(cell) for cell in remaining)
        if not positions:
            return 1

        low_target = self._cell(lane, positions[0])
        high_target = self._cell(lane, positions[-1])
        current = (drone.x, drone.y)
        low_path = self.grid.shortest_path(
            current,
            low_target,
            self.sweep_axis,
        )
        high_path = self.grid.shortest_path(
            current,
            high_target,
            self.sweep_axis,
        )
        low_cost = len(low_path) if low_path else float("inf")
        high_cost = len(high_path) if high_path else float("inf")
        return 1 if low_cost <= high_cost else -1

    def _target_in_committed_lane(self, drone):
        remaining = self.grid.unexplored_in_lane(
            drone.committed_lane,
            self.sweep_axis,
        )
        if not remaining:
            return None
        return min(
            remaining,
            key=lambda cell: (
                self._position_in_lane(cell)
                if drone.sweep_direction == 1
                else -self._position_in_lane(cell)
            ),
        )

    def get_next_move(self, drone):
        if drone.is_frozen:
            return None

        if (
            drone.committed_lane is None
            or not self.grid.unexplored_in_lane(
                drone.committed_lane,
                self.sweep_axis,
            )
        ):
            drone.committed_lane = self._select_lane(drone)
            if drone.committed_lane is None:
                return None
            drone.sweep_direction = self._choose_direction(
                drone,
                drone.committed_lane,
            )

        target = self._target_in_committed_lane(drone)
        if target is None:
            return None

        # PCP keeps its fixed round-robin lane ownership, but it should scan
        # those lanes in a boustrophedon pattern. When a UAV completes one
        # row at a field end, transfer directly to the same end of its next
        # assigned row instead of stopping over every completed crop while
        # returning to station 1.
        current_position = self._position_in_lane((drone.x, drone.y))
        target_position = self._position_in_lane(target)
        if (
            current_position in (0, self.lane_length - 1)
            and target_position == current_position
        ):
            return target

        path = self.grid.shortest_path(
            (drone.x, drone.y),
            target,
            self.sweep_axis,
        )
        if path:
            return path[1] if len(path) > 1 else path[0]

        drone.committed_lane = None
        drone.sweep_direction = None
        # PCP deliberately does not help another UAV's assigned lanes.
        return None
