from Planners.lp_planner import LPPlanner


class WorkloadBalancingLPPlanner(LPPlanner):
    """LP planner with safe opposite-end assistance on active crop lanes.

    Rows are processed in batches containing one nominal row per UAV. A UAV
    must complete its own row in the active batch before it can become a
    helper. It then joins the nearest unfinished row in that same batch and
    scans from the end opposite the nominal owner. The next batch cannot start
    until every row in the current batch is complete.

    Targets are reserved for the duration of each planning round. The owner
    and helpers therefore cannot select the same crop, and their monotonic
    opposite-end sweeps stop naturally before their paths can cross.
    """

    def __init__(
            self,
            grid,
            drones,
            sweep_axis="column",
            action_durations=None,
    ):
        super().__init__(grid, drones, sweep_axis=sweep_axis)
        self.action_durations = dict(
            action_durations or grid.ACTION_DURATIONS
        )
        missing = set(grid.ACTION_DURATIONS) - set(self.action_durations)
        if missing:
            raise ValueError(
                "Missing action durations for: "
                + ", ".join(sorted(missing))
            )

        self.nominal_owner = {
            lane: lane % len(drones)
            for lane in range(self.lane_count)
        }
        self.workload_transfer_events = []
        self._round_reserved_cells = set()
        self._helper_direction = {}
        self._helper_donor = {}

    def begin_planning_round(self, reserved_cells=None):
        """Start a round while preserving targets already in flight.

        In the real-time AirSim scheduler, one UAV may still be travelling to
        a crop when a faster peer becomes ready for its next assignment.
        Those in-flight targets must remain unavailable until their captures
        finish.
        """
        self._round_reserved_cells = set(reserved_cells or ())

    def _lane_workload(self, lane):
        return sum(
            self.action_durations[self.grid.get_task(*cell)]
            for cell in self.grid.unexplored_in_lane(
                lane,
                self.sweep_axis,
            )
        )

    def _active_batch_remaining(self):
        batch_size = len(self.drones)
        for batch_start in range(0, self.lane_count, batch_size):
            batch_lanes = range(
                batch_start,
                min(batch_start + batch_size, self.lane_count),
            )
            remaining = {
                lane: self.grid.unexplored_in_lane(lane, self.sweep_axis)
                for lane in batch_lanes
            }
            remaining = {
                lane: cells for lane, cells in remaining.items() if cells
            }
            if remaining:
                return batch_start, remaining
        return None, {}

    def _stop_helping(self, drone):
        drone.helper_mode = False
        self._helper_direction.pop(drone.drone_id, None)
        self._helper_donor.pop(drone.drone_id, None)

    def _select_lane(self, drone):
        batch_start, remaining = self._active_batch_remaining()
        if not remaining:
            self._stop_helping(drone)
            return None

        # Complete the UAV's own row in this batch before helping a peer.
        own_lane = batch_start + drone.drone_id
        if own_lane in remaining:
            self._stop_helping(drone)
            return own_lane

        # Help only on a row the nominal owner is actively scanning. This
        # makes the behavior visible and prevents a helper from taking future
        # work before its owner has started it.
        current_lane = (
            drone.y if self.sweep_axis == "column" else drone.x
        )
        donor_options = []
        for donor in self.drones:
            if donor is drone or donor.is_frozen:
                continue
            lane = donor.committed_lane
            if lane is None or lane not in remaining:
                continue
            if self.nominal_owner.get(lane) != donor.drone_id:
                continue
            donor_options.append((
                abs(lane - current_lane),
                lane,
                donor.drone_id,
                donor,
            ))

        if not donor_options:
            self._stop_helping(drone)
            return None

        _, lane, _, donor = min(
            donor_options,
            key=lambda item: (item[0], item[1], item[2]),
        )
        owner_direction = donor.sweep_direction
        if owner_direction not in (-1, 1):
            owner_direction = super()._choose_direction(donor, lane)
        helper_direction = -owner_direction
        available_cells = [
            cell
            for cell in remaining[lane]
            if cell not in self._round_reserved_cells
        ]
        if not available_cells:
            self._stop_helping(drone)
            return None
        positions = sorted(
            self._position_in_lane(cell) for cell in available_cells
        )
        entry_position = (
            positions[0] if helper_direction == 1 else positions[-1]
        )

        drone.helper_mode = True
        self._helper_direction[drone.drone_id] = helper_direction
        self._helper_donor[drone.drone_id] = donor.drone_id
        self.workload_transfer_events.append({
            "helper_drone_id": drone.drone_id,
            "donor_drone_id": donor.drone_id,
            "lane": lane,
            "cell_count": len(available_cells),
            "estimated_service_seconds": self._lane_workload(lane),
            "entry_station": entry_position + 1,
            "helper_direction": (
                "ascending" if helper_direction == 1 else "descending"
            ),
            "shared_active_lane": True,
        })
        return lane

    def _choose_direction(self, drone, lane):
        if drone.helper_mode:
            helper_direction = self._helper_direction.get(drone.drone_id)
            if helper_direction in (-1, 1):
                return helper_direction
        return super()._choose_direction(drone, lane)

    def _target_in_committed_lane(self, drone):
        remaining = [
            cell
            for cell in self.grid.unexplored_in_lane(
                drone.committed_lane,
                self.sweep_axis,
            )
            if cell not in self._round_reserved_cells
        ]
        if not remaining:
            return None

        current_cell = (drone.x, drone.y)
        if current_cell in remaining:
            return current_cell

        current_lane = (
            drone.y if self.sweep_axis == "column" else drone.x
        )
        if current_lane == drone.committed_lane:
            current_position = self._position_in_lane(current_cell)
            next_position = current_position + drone.sweep_direction
            lane_length = (
                self.grid.rows
                if self.sweep_axis == "column"
                else self.grid.cols
            )
            if not 0 <= next_position < lane_length:
                return None
            next_cell = self._cell(
                drone.committed_lane,
                next_position,
            )
            # Do not jump over a station completed or reserved by a peer.
            # Reaching that boundary means the opposing sweeps have met.
            return next_cell if next_cell in remaining else None

        return min(
            remaining,
            key=lambda cell: (
                self._position_in_lane(cell)
                if drone.sweep_direction == 1
                else -self._position_in_lane(cell)
            ),
        )

    def get_next_move(self, drone):
        previous_lane = drone.committed_lane
        move = super().get_next_move(drone)
        newly_committed_lane = (
            move is not None
            and previous_lane != drone.committed_lane
        )
        if newly_committed_lane:
            # Enter every newly committed lane directly at its selected end.
            # AirSimController supplies the protected transfer altitude, so
            # walking through already-scanned stations to reach a boundary
            # would be both unnecessary and less safe.
            move = self._target_in_committed_lane(drone)
        if move is None or move in self._round_reserved_cells:
            return None
        self._round_reserved_cells.add(move)
        return move

    def pop_workload_transfer_events(self):
        events = list(self.workload_transfer_events)
        self.workload_transfer_events.clear()
        return events
