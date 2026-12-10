class LPPlanner:
    """Adaptive lane-commitment planner based on MultiAgentAgriCoverage."""

    def __init__(self, grid, drones, sweep_axis="column"):
        if sweep_axis not in ("column", "row"):
            raise ValueError("sweep_axis must be 'column' or 'row'.")
        self.grid = grid
        self.drones = drones
        self.sweep_axis = sweep_axis

    @property
    def lane_count(self):
        return self.grid.cols if self.sweep_axis == "column" else self.grid.rows

    def _position_in_lane(self, cell):
        return cell[0] if self.sweep_axis == "column" else cell[1]

    def _cell(self, lane, position):
        return (
            (position, lane)
            if self.sweep_axis == "column"
            else (lane, position)
        )

    def _active_commitments(self, excluding):
        return {
            other.committed_lane
            for other in self.drones
            if other is not excluding
            and not other.is_frozen
            and other.committed_lane is not None
            and self.grid.unexplored_in_lane(
                other.committed_lane, self.sweep_axis
            )
        }

    def _select_lane(self, drone):
        remaining = {
            lane: self.grid.unexplored_in_lane(lane, self.sweep_axis)
            for lane in range(self.lane_count)
        }
        remaining = {
            lane: cells for lane, cells in remaining.items() if cells
        }
        if not remaining:
            return None

        occupied = self._active_commitments(excluding=drone)
        unoccupied = {
            lane: cells
            for lane, cells in remaining.items()
            if lane not in occupied
        }

        if unoccupied:
            drone.helper_mode = False

            # If only one row remains, let the nearest available UAV take
            # it.  Planning is evaluated one UAV at a time; without this
            # arbitration the first UAV in the list can claim a row beyond
            # a closer hovering peer and fly straight through that peer at
            # the field boundary.
            if len(unoccupied) == 1:
                remaining_lane = next(iter(unoccupied))
                available_drones = [
                    other
                    for other in self.drones
                    if not other.is_frozen
                    and (
                        other.committed_lane is None
                        or not self.grid.unexplored_in_lane(
                            other.committed_lane,
                            self.sweep_axis,
                        )
                    )
                ]
                nearest_drone = min(
                    available_drones,
                    key=lambda other: (
                        abs(
                            remaining_lane
                            - (
                                other.y
                                if self.sweep_axis == "column"
                                else other.x
                            )
                        ),
                        other.drone_id,
                    ),
                )
                if nearest_drone is not drone:
                    return None

            current_lane = (
                drone.y if self.sweep_axis == "column" else drone.x
            )
            return min(
                unoccupied,
                key=lambda lane: (abs(lane - current_lane), lane),
            )

        # A failed UAV's abandoned lane is not an active commitment and is
        # therefore available above. If every remaining lane is already
        # owned by an active UAV, wait instead of entering the same lane as
        # that peer. Shared-lane work creates converging flight paths and is
        # unnecessary for fault recovery.
        drone.helper_mode = False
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
            current, low_target, self.sweep_axis
        )
        high_path = self.grid.shortest_path(
            current, high_target, self.sweep_axis
        )
        low_cost = len(low_path) if low_path else float("inf")
        high_cost = len(high_path) if high_path else float("inf")
        return 1 if low_cost <= high_cost else -1

    def _target_in_committed_lane(self, drone):
        remaining = self.grid.unexplored_in_lane(
            drone.committed_lane, self.sweep_axis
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
                drone.committed_lane, self.sweep_axis
            )
        ):
            drone.committed_lane = self._select_lane(drone)
            if drone.committed_lane is None:
                return None
            drone.sweep_direction = self._choose_direction(
                drone, drone.committed_lane
            )

        target = self._target_in_committed_lane(drone)
        if target is None:
            return None

        # At a field end, transfer directly to the same end of the committed
        # lane.  A helper can receive its next lane while it is still moving
        # through the completed part of a failed UAV's lane.  By the time it
        # reaches the boundary that assignment is no longer "new", so gating
        # this shortcut on the assignment round inserted an unnecessary stop
        # in the neighboring UAV's completed row.  Applying the shortcut at
        # every matching boundary keeps post-failure row starts synchronized.
        current_position = self._position_in_lane((drone.x, drone.y))
        target_position = self._position_in_lane(target)
        lane_length = (
            self.grid.rows
            if self.sweep_axis == "column"
            else self.grid.cols
        )
        if (
            current_position in (0, lane_length - 1)
            and target_position == current_position
        ):
            return target

        path = self.grid.shortest_path(
            (drone.x, drone.y), target, self.sweep_axis
        )
        if not path:
            drone.committed_lane = None
            drone.sweep_direction = None
            return None
        return path[1] if len(path) > 1 else path[0]
