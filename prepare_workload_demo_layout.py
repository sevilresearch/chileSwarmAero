"""Prepare the 15-row Unreal farm for the unequal-workload demonstration."""

from AirSimBridge.airsim_controller import AirSimController
from Environment.grid import Grid
from Experiments.crop_layout import export_crop_layout
from Experiments.workload_balancing import (
    ACTION_SERVICE_DURATIONS,
    configure_workload_demo_grid,
)


FARM_ROWS = 15
STATIONS_PER_ROW = 12


def main():
    grid = Grid(
        rows=FARM_ROWS,
        cols=STATIONS_PER_ROW,
        task_mode="uniform",
        obstacle_rate=0.0,
        seed=20261025,
    )
    counts = configure_workload_demo_grid(
        grid,
        active_rows=FARM_ROWS,
        mark_inactive_rows=False,
    )
    controller = AirSimController(
        altitude=-3,
        velocity=2,
        row_spacing=2,
        column_spacing=5,
        scan_start_y=1.5,
    )
    layout_path = export_crop_layout(
        grid,
        controller,
        controller.crop_layout_path,
    )

    print("Unequal-workload Unreal layout prepared.")
    print(f"Layout: {layout_path}")
    print(
        "Repeating row pattern: "
        f"inspection ({ACTION_SERVICE_DURATIONS['inspection']:g} s), "
        f"watering ({ACTION_SERVICE_DURATIONS['watering']:g} s), "
        f"planting ({ACTION_SERVICE_DURATIONS['planting']:g} s)."
    )
    print(f"Full 15-row visual counts: {counts}")
    print(
        "Next, run build_presentation_farm.py inside Unreal Editor and "
        "wait for PRESENTATION FARM COMPLETE before pressing Play."
    )


if __name__ == "__main__":
    main()
